//! Strictly iterative reducible-CFG structurizer with minimal cut-set
//! state-dispatch fallback for irreducible CFGs.
//!
//! Zero recursion is used anywhere in this module (neither in analysis nor in
//! output representation), so even 10,000+-block CFG chains never overflow the
//! host Rust call stack or Wasm runtime control-flow nesting limits.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, EhAux, Function, InstFlags, Opcode, TypeId, ValueId};
use wz_target::OptLevel;

use crate::WasmError;
use crate::opt_size::should_use_br_table;

/// Structured WebAssembly control-flow label.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CfgLabel {
    /// Forward merge `block` whose `end` begins `BlockId`.
    Merge(BlockId),
    /// Natural loop header `loop` whose start is `BlockId`.
    Loop(BlockId),
    /// Local trampoline / case `block` for a `Switch` `br_table`.
    SwitchCase(u32),
    /// Structured `if` / `else` / `end` frame.
    If(u32),
    /// Outer `loop` for the irreducible state-dispatch machine.
    DispatchLoop,
    /// Per-block `block` inside an irreducible state dispatcher.
    DispatchCase(u32),
}

/// Flat structured control-flow operations consumed linearly by `emit.rs`.
///
/// Using a flat `Vec<CfgOp>` rather than a recursive AST guarantees O(1) Rust
/// stack usage during construction, traversal, and `Drop`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CfgOp {
    /// Opens a `block` (`BlockType::Empty`) pushing `label` onto `label_stack`.
    BeginBlock(CfgLabel),
    /// Opens a `loop` (`BlockType::Empty`) pushing `label` onto `label_stack`.
    BeginLoop(CfgLabel),
    /// Evaluates `cond` (`i1`/`i32`) and opens `if` pushing `label`.
    BeginIf { label: CfgLabel, cond: ValueId },
    /// Evaluates `(val == imm)` and opens `if` pushing `label`.
    BeginIfEq {
        label: CfgLabel,
        val: ValueId,
        imm: u128,
        ty: TypeId,
    },
    /// Emits `else` for the current `If` label on top of `label_stack`.
    Else(CfgLabel),
    /// Emits `end`, popping `label` and asserting exact top-of-stack match.
    End(CfgLabel),
    /// Emits all non-phi, non-terminator instructions of `BlockId`.
    BlockBody(BlockId),
    /// Emits parallel SSA phi-copy moves for control-flow edge `(pred -> succ)`.
    PhiMove { pred: BlockId, succ: BlockId },
    /// Emits `br <depth(label)>`.
    Br(CfgLabel),
    /// Evaluates `(val == imm)` and emits `br_if <depth(target)>`.
    BrIfEq {
        val: ValueId,
        imm: u128,
        ty: TypeId,
        target: CfgLabel,
    },
    /// Evaluates `(scrutinee - base_key)` and emits `br_table`.
    BrTable {
        scrutinee: ValueId,
        scrut_ty: TypeId,
        base_key: u64,
        targets: Vec<CfgLabel>,
        default: CfgLabel,
    },
    /// Sets the irreducible dispatcher `$state` local to `state_idx`.
    SetState(u32),
    /// Emits `local.get $state; br_table 0..num_blocks` for the irreducible dispatcher.
    StateDispatch { num_blocks: u32 },
    /// Evaluates `($state < mid)` and opens `if` (binary-search dispatcher for large irreducible CFGs).
    BeginIfStateLt { label: CfgLabel, mid: u32 },
    /// Emits the `Return` terminator of `BlockId`.
    Return(BlockId),
    /// Emits the `TailCall` terminator of `BlockId`.
    TailCall(BlockId),
    /// Emits the `Trap` terminator of `BlockId` (`unreachable`).
    Trap(BlockId),
    /// Emits Wasm `unreachable`.
    Unreachable,
    /// Executes the `Invoke` terminator of `BlockId` inside a `try_table` and
    /// opens an `if` (pushing `label`) whose `then` arm is `normal_bb` and
    /// `else` arm is `unwind_bb`.
    InvokeCheck { label: CfgLabel, bb: BlockId },
    /// Emits the `Resume` terminator of `BlockId` (`throw_ref` / `throw`).
    Resume(BlockId),
    /// Emits `CleanupRet(tok, None)` (unwinds out of function via `throw_ref`).
    CleanupRetUnwind(BlockId),
    /// Emits `CatchSwitch` with no handlers and no unwind dest (unwinds via `throw_ref`).
    CatchSwitchRethrow(BlockId),
}

/// Complete structured control-flow plan for a single `wz-ir` function.
#[derive(Clone, Debug)]
pub struct StructuredCfg {
    /// Flat sequence of structured Wasm control-flow operations.
    pub ops: Vec<CfgOp>,
    /// `true` if the CFG was reducible (structured without a state-dispatch local).
    pub is_reducible: bool,
    /// `true` if the function requires an `i32` `$state` local for irreducible dispatch.
    pub needs_state_local: bool,
    /// Maximum Wasm control-flow `label_stack` depth reached during emission.
    pub max_label_depth: usize,
    /// Number of reachable basic blocks emitted.
    pub reachable_blocks: usize,
}

/// Terminator summary extracted directly from a block's last instruction.
#[derive(Clone, Debug)]
enum Term {
    Jump(BlockId),
    Branch {
        cond: ValueId,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Switch {
        scrutinee: ValueId,
        scrut_ty: TypeId,
        default_bb: BlockId,
        cases: Vec<(u128, BlockId)>,
    },
    Return,
    TailCall,
    Trap,
    Unreachable,
    Invoke {
        normal_bb: BlockId,
        unwind_bb: BlockId,
    },
    Resume,
    CleanupRetUnwind,
    CatchSwitchRethrow,
}

impl Term {
    fn for_each_succ(&self, mut f: impl FnMut(BlockId)) {
        match self {
            Self::Jump(t) => f(*t),
            Self::Branch {
                then_bb, else_bb, ..
            } => {
                f(*then_bb);
                if else_bb != then_bb {
                    f(*else_bb);
                }
            }
            Self::Switch {
                default_bb, cases, ..
            } => {
                for &(_, target) in cases {
                    f(target);
                }
                f(*default_bb);
            }
            Self::Invoke {
                normal_bb,
                unwind_bb,
            } => {
                f(*normal_bb);
                if unwind_bb != normal_bb {
                    f(*unwind_bb);
                }
            }
            Self::Return
            | Self::TailCall
            | Self::Trap
            | Self::Unreachable
            | Self::Resume
            | Self::CleanupRetUnwind
            | Self::CatchSwitchRethrow => {}
        }
    }
}

fn extract_term(func: &Function, bb: BlockId, eh_enabled: bool) -> Result<Term, WasmError> {
    let block = &func.blocks[bb.index()];
    if block.last_inst.is_invalid() {
        return Ok(Term::Unreachable);
    }
    let inst = &func.insts[block.last_inst.index()];
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Jump => {
            if ops.is_empty() {
                return Err(WasmError::InvalidIr(format!(
                    "{}: Jump in bb{} missing target",
                    func.name,
                    bb.index()
                )));
            }
            Ok(Term::Jump(BlockId::new(ops[0])))
        }
        Opcode::Branch => {
            if ops.len() < 3 {
                return Err(WasmError::InvalidIr(format!(
                    "{}: Branch in bb{} missing operands",
                    func.name,
                    bb.index()
                )));
            }
            let cond = ValueId::new(ops[0]);
            let then_bb = BlockId::new(ops[1]);
            let else_bb = BlockId::new(ops[2]);
            if then_bb == else_bb {
                Ok(Term::Jump(then_bb))
            } else {
                Ok(Term::Branch {
                    cond,
                    then_bb,
                    else_bb,
                })
            }
        }
        Opcode::Switch => {
            if ops.len() < 2 {
                return Err(WasmError::InvalidIr(format!(
                    "{}: Switch in bb{} missing operands",
                    func.name,
                    bb.index()
                )));
            }
            let scrutinee = ValueId::new(ops[0]);
            let scrut_ty = func
                .value_meta(scrutinee)
                .ok_or_else(|| {
                    WasmError::InvalidIr(format!(
                        "{}: Switch scrutinee invalid in bb{}",
                        func.name,
                        bb.index()
                    ))
                })?
                .ty;
            let default_bb = BlockId::new(ops[1]);
            let sw = func.aux_switches.get(inst.aux as usize).ok_or_else(|| {
                WasmError::InvalidIr(format!(
                    "{}: Switch aux index {} out of bounds",
                    func.name, inst.aux
                ))
            })?;
            Ok(Term::Switch {
                scrutinee,
                scrut_ty,
                default_bb,
                cases: sw.cases.clone(),
            })
        }
        Opcode::Return => Ok(Term::Return),
        Opcode::TailCall => Ok(Term::TailCall),
        Opcode::Trap => Ok(Term::Trap),
        Opcode::Unreachable => Ok(Term::Unreachable),
        Opcode::Invoke => {
            if !eh_enabled {
                return Err(WasmError::Unsupported(format!(
                    "{}: exception-handling terminator `{}` requires `+exception-handling` on wasm32",
                    func.name, inst.op
                )));
            }
            if ops.len() < 2 {
                return Err(WasmError::InvalidIr(format!(
                    "{}: Invoke in bb{} missing normal/unwind targets",
                    func.name,
                    bb.index()
                )));
            }
            Ok(Term::Invoke {
                normal_bb: BlockId::new(ops[0]),
                unwind_bb: BlockId::new(ops[1]),
            })
        }
        Opcode::Resume => {
            if !eh_enabled {
                return Err(WasmError::Unsupported(format!(
                    "{}: exception-handling terminator `{}` requires `+exception-handling` on wasm32",
                    func.name, inst.op
                )));
            }
            Ok(Term::Resume)
        }
        Opcode::CatchSwitch => {
            if !eh_enabled {
                return Err(WasmError::Unsupported(format!(
                    "{}: exception-handling terminator `{}` requires `+exception-handling` on wasm32",
                    func.name, inst.op
                )));
            }
            let Some(EhAux::CatchSwitch {
                handlers,
                unwind_dest,
                ..
            }) = func.aux_eh.get(inst.aux as usize)
            else {
                return Err(WasmError::InvalidIr(format!(
                    "{}: CatchSwitch aux index {} invalid in bb{}",
                    func.name,
                    inst.aux,
                    bb.index()
                )));
            };
            if let Some(&first_handler) = handlers.first() {
                Ok(Term::Jump(first_handler))
            } else if let Some(u) = *unwind_dest {
                Ok(Term::Jump(u))
            } else {
                Ok(Term::CatchSwitchRethrow)
            }
        }
        Opcode::CatchRet => {
            if !eh_enabled {
                return Err(WasmError::Unsupported(format!(
                    "{}: exception-handling terminator `{}` requires `+exception-handling` on wasm32",
                    func.name, inst.op
                )));
            }
            if ops.len() < 2 {
                return Err(WasmError::InvalidIr(format!(
                    "{}: CatchRet in bb{} missing target block",
                    func.name,
                    bb.index()
                )));
            }
            Ok(Term::Jump(BlockId::new(ops[1])))
        }
        Opcode::CleanupRet => {
            if !eh_enabled {
                return Err(WasmError::Unsupported(format!(
                    "{}: exception-handling terminator `{}` requires `+exception-handling` on wasm32",
                    func.name, inst.op
                )));
            }
            if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                if ops.len() < 2 {
                    return Err(WasmError::InvalidIr(format!(
                        "{}: CleanupRet in bb{} missing unwind dest",
                        func.name,
                        bb.index()
                    )));
                }
                Ok(Term::Jump(BlockId::new(ops[1])))
            } else {
                Ok(Term::CleanupRetUnwind)
            }
        }
        other => Err(WasmError::InvalidIr(format!(
            "{}: bb{} ends with non-terminator `{other}`",
            func.name,
            bb.index()
        ))),
    }
}

fn block_has_phis(func: &Function, bb: BlockId) -> bool {
    let first = func.blocks[bb.index()].first_inst;
    !first.is_invalid() && func.insts[first.index()].op == Opcode::Phi
}

/// Computes `(base_key, span)` for a `Switch` if it is eligible for `br_table` lowering.
fn select_br_table_range(
    scrut_ty: TypeId,
    cases: &[(u128, BlockId)],
    opt_level: OptLevel,
) -> Option<(u64, usize)> {
    let bits = scrut_ty.int_bits()?;
    if bits > 64 || cases.len() < 2 {
        return None;
    }

    // Try unsigned key span.
    let mut min_u = u64::MAX;
    let mut max_u = 0u64;
    for &(k, _) in cases {
        let ku = k as u64;
        min_u = min_u.min(ku);
        max_u = max_u.max(ku);
    }
    let span_u = max_u.checked_sub(min_u).and_then(|d| d.checked_add(1));

    // Also try signed key span for 32/64-bit scrutinees (e.g. cases -2, -1, 0, 1).
    let span_s: Option<(u64, u64)> = if bits == 32 {
        let mut min_s = i32::MAX;
        let mut max_s = i32::MIN;
        for &(k, _) in cases {
            let ks = (k as u32) as i32;
            min_s = min_s.min(ks);
            max_s = max_s.max(ks);
        }
        let d = (i64::from(max_s) - i64::from(min_s)) as u64;
        d.checked_add(1).map(|sp| ((min_s as u32) as u64, sp))
    } else if bits == 64 {
        let mut min_s = i64::MAX;
        let mut max_s = i64::MIN;
        for &(k, _) in cases {
            let ks = k as i64;
            min_s = min_s.min(ks);
            max_s = max_s.max(ks);
        }
        max_s
            .checked_sub(min_s)
            .and_then(|d| (d as u64).checked_add(1))
            .map(|sp| (min_s as u64, sp))
    } else {
        None
    };

    let (base_key, span) = match (span_u, span_s) {
        (Some(su), Some((bs, ss))) => {
            if ss < su {
                (bs, ss)
            } else {
                (min_u, su)
            }
        }
        (Some(su), None) => (min_u, su),
        (None, Some((bs, ss))) => (bs, ss),
        (None, None) => return None,
    };

    if should_use_br_table(cases.len(), span, opt_level) {
        Some((base_key, span as usize))
    } else {
        None
    }
}

/// Structurizes `func`'s CFG iteratively into a flat `StructuredCfg` (without EH).
pub fn structurize_function(
    func: &Function,
    opt_level: OptLevel,
) -> Result<StructuredCfg, WasmError> {
    structurize_function_with_eh(func, opt_level, false)
}

/// Structurizes `func`'s CFG iteratively into a flat `StructuredCfg`, optionally
/// permitting Wasm `+exception-handling` terminators (`Invoke`, `Resume`, etc.).
pub fn structurize_function_with_eh(
    func: &Function,
    opt_level: OptLevel,
    eh_enabled: bool,
) -> Result<StructuredCfg, WasmError> {
    if func.blocks.is_empty() {
        return Ok(StructuredCfg {
            ops: vec![CfgOp::Unreachable],
            is_reducible: true,
            needs_state_local: false,
            max_label_depth: 0,
            reachable_blocks: 0,
        });
    }

    let num_blocks = func.blocks.len();
    let mut terms: Vec<Option<Term>> = vec![None; num_blocks];

    // 1. Iterative DFS postorder -> RPO over reachable blocks from bb0.
    let mut visited = vec![false; num_blocks];
    let mut postorder: Vec<BlockId> = Vec::with_capacity(num_blocks);
    let mut dfs_stack: Vec<(BlockId, Vec<BlockId>, usize)> = Vec::new();

    let entry = BlockId::new(0);
    visited[0] = true;
    let entry_term = extract_term(func, entry, eh_enabled)?;
    let mut entry_succs = Vec::new();
    entry_term.for_each_succ(|s| entry_succs.push(s));
    terms[0] = Some(entry_term);
    dfs_stack.push((entry, entry_succs, 0));

    while let Some((bb, succs, next_idx)) = dfs_stack.last_mut() {
        if *next_idx < succs.len() {
            let succ = succs[*next_idx];
            *next_idx += 1;
            let si = succ.index();
            if si >= num_blocks {
                return Err(WasmError::InvalidIr(format!(
                    "{}: successor block bb{si} out of bounds",
                    func.name
                )));
            }
            if !visited[si] {
                visited[si] = true;
                let sterm = extract_term(func, succ, eh_enabled)?;
                let mut s_succs = Vec::new();
                sterm.for_each_succ(|s| s_succs.push(s));
                terms[si] = Some(sterm);
                dfs_stack.push((succ, s_succs, 0));
            }
        } else {
            let done_bb = *bb;
            dfs_stack.pop();
            postorder.push(done_bb);
        }
    }

    postorder.reverse();
    let rpo = postorder;
    let n = rpo.len();
    let mut rpo_of = vec![usize::MAX; num_blocks];
    for (i, &bb) in rpo.iter().enumerate() {
        rpo_of[bb.index()] = i;
    }

    // 2. Build predecessor lists in RPO space (deduplicated for dominators).
    let mut preds_rpo: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u_rpo, &u_bb) in rpo.iter().enumerate() {
        if let Some(ref term) = terms[u_bb.index()] {
            term.for_each_succ(|v_bb| {
                let v_rpo = rpo_of[v_bb.index()];
                if v_rpo != usize::MAX && !preds_rpo[v_rpo].contains(&u_rpo) {
                    preds_rpo[v_rpo].push(u_rpo);
                }
            });
        }
    }

    // 3. Iterative Cooper-Harvey-Kennedy dominator tree in RPO indices.
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;

    let intersect = |idom: &[usize], mut b1: usize, mut b2: usize| -> usize {
        while b1 != b2 {
            while b1 > b2 {
                b1 = idom[b1];
            }
            while b2 > b1 {
                b2 = idom[b2];
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut new_idom = usize::MAX;
            for &p in &preds_rpo[b] {
                if idom[p] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        p
                    } else {
                        intersect(&idom, p, new_idom)
                    };
                }
            }
            if new_idom != usize::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    let dominates = |a: usize, mut b: usize| -> bool {
        if a == 0 {
            return true;
        }
        while b > a {
            b = idom[b];
        }
        b == a
    };

    // 4. Reducibility & natural loop header detection.
    // By Hecht-Ullman, a CFG is reducible iff every retreating edge (v_rpo <= u_rpo)
    // satisfies `dominates(v_rpo, u_rpo)`.
    let mut is_reducible = true;
    let mut loop_latches: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for (u_rpo, &u_bb) in rpo.iter().enumerate() {
        if let Some(ref term) = terms[u_bb.index()] {
            term.for_each_succ(|v_bb| {
                let v_rpo = rpo_of[v_bb.index()];
                if v_rpo <= u_rpo {
                    if dominates(v_rpo, u_rpo) {
                        loop_latches.entry(v_rpo).or_default().push(u_rpo);
                    } else {
                        is_reducible = false;
                    }
                }
            });
        }
    }

    if !is_reducible {
        return Ok(structurize_irreducible(func, &rpo, &rpo_of, &terms));
    }

    // 5. Compute natural loop body membership for each loop header (iteratively).
    let mut loop_members: FxHashMap<usize, FxHashSet<usize>> = FxHashMap::default();
    for (&header, latches) in &loop_latches {
        let mut members = FxHashSet::default();
        members.insert(header);
        let mut stack = Vec::new();
        for &latch in latches {
            if members.insert(latch) {
                stack.push(latch);
            }
        }
        while let Some(cur) = stack.pop() {
            for &p in &preds_rpo[cur] {
                if members.insert(p) {
                    stack.push(p);
                }
            }
        }
        loop_members.insert(header, members);
    }

    // 6. Identify merge nodes: blocks with >= 2 incoming forward edges (counting
    //    multiplicity across Switch cases so duplicate-target switches never emit a
    //    block twice).
    let mut forward_in_count = vec![0u32; n];
    for (u_rpo, &u_bb) in rpo.iter().enumerate() {
        if let Some(ref term) = terms[u_bb.index()] {
            term.for_each_succ(|v_bb| {
                let v_rpo = rpo_of[v_bb.index()];
                let is_back_edge = v_rpo <= u_rpo && dominates(v_rpo, u_rpo);
                if !is_back_edge {
                    forward_in_count[v_rpo] = forward_in_count[v_rpo].saturating_add(1);
                }
            });
        }
    }

    let is_merge: Vec<bool> = (0..n).map(|i| i > 0 && forward_in_count[i] >= 2).collect();

    // Partition each dominator's merge children into outer vs inner loop merges
    // (automatically sorted in ascending RPO order).
    let mut outer_merges: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut inner_merges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for v_rpo in 1..n {
        if is_merge[v_rpo] {
            let parent = idom[v_rpo];
            if let Some(members) = loop_members.get(&parent) {
                if members.contains(&v_rpo) {
                    inner_merges[parent].push(v_rpo);
                } else {
                    outer_merges[parent].push(v_rpo);
                }
            } else {
                outer_merges[parent].push(v_rpo);
            }
        }
    }

    // 7. Strictly iterative worklist emission with explicit label_stack tracking.
    #[derive(Clone, Debug)]
    enum Frame {
        DoTree(usize),
        DoNode(usize),
        EmitBeginBlock(CfgLabel),
        EmitBeginLoop(CfgLabel),
        EmitBeginIf {
            label: CfgLabel,
            cond: ValueId,
        },
        EmitInvokeCheck {
            label: CfgLabel,
            bb: BlockId,
        },
        EmitBeginIfEq {
            label: CfgLabel,
            val: ValueId,
            imm: u128,
            ty: TypeId,
        },
        EmitElse(CfgLabel),
        EmitEnd(CfgLabel),
        EmitEdge {
            pred: BlockId,
            succ: BlockId,
        },
        EmitBrTable {
            scrutinee: ValueId,
            scrut_ty: TypeId,
            base_key: u64,
            targets: Vec<CfgLabel>,
            default: CfgLabel,
        },
        EmitBrIfEq {
            val: ValueId,
            imm: u128,
            ty: TypeId,
            target: CfgLabel,
        },
    }

    let mut ops: Vec<CfgOp> = Vec::with_capacity(n * 4);
    let mut label_stack: Vec<CfgLabel> = Vec::new();
    let mut max_label_depth: usize = 0;
    let mut next_if_id: u32 = 0;
    let mut next_switch_case_id: u32 = 0;

    let mut work: Vec<Frame> = Vec::with_capacity(64);
    work.push(Frame::DoTree(0));

    let resolve_active_label = |label_stack: &[CfgLabel], target: BlockId| -> Option<CfgLabel> {
        let loop_lbl = CfgLabel::Loop(target);
        if label_stack.contains(&loop_lbl) {
            return Some(loop_lbl);
        }
        let merge_lbl = CfgLabel::Merge(target);
        if label_stack.contains(&merge_lbl) {
            return Some(merge_lbl);
        }
        None
    };

    while let Some(frame) = work.pop() {
        match frame {
            Frame::EmitBeginBlock(lbl) => {
                ops.push(CfgOp::BeginBlock(lbl));
                label_stack.push(lbl);
                max_label_depth = max_label_depth.max(label_stack.len());
            }
            Frame::EmitBeginLoop(lbl) => {
                ops.push(CfgOp::BeginLoop(lbl));
                label_stack.push(lbl);
                max_label_depth = max_label_depth.max(label_stack.len());
            }
            Frame::EmitBeginIf { label, cond } => {
                ops.push(CfgOp::BeginIf { label, cond });
                label_stack.push(label);
                max_label_depth = max_label_depth.max(label_stack.len());
            }
            Frame::EmitInvokeCheck { label, bb } => {
                ops.push(CfgOp::InvokeCheck { label, bb });
                label_stack.push(label);
                max_label_depth = max_label_depth.max(label_stack.len());
            }
            Frame::EmitBeginIfEq {
                label,
                val,
                imm,
                ty,
            } => {
                ops.push(CfgOp::BeginIfEq {
                    label,
                    val,
                    imm,
                    ty,
                });
                label_stack.push(label);
                max_label_depth = max_label_depth.max(label_stack.len());
            }
            Frame::EmitElse(lbl) => {
                debug_assert_eq!(label_stack.last(), Some(&lbl));
                ops.push(CfgOp::Else(lbl));
            }
            Frame::EmitEnd(lbl) => {
                let popped = label_stack.pop();
                debug_assert_eq!(
                    popped,
                    Some(lbl),
                    "unbalanced label stack on End({lbl:?}): top was {popped:?}"
                );
                ops.push(CfgOp::End(lbl));
            }
            Frame::EmitBrTable {
                scrutinee,
                scrut_ty,
                base_key,
                targets,
                default,
            } => {
                debug_assert!(label_stack.contains(&default));
                debug_assert!(targets.iter().all(|t| label_stack.contains(t)));
                ops.push(CfgOp::BrTable {
                    scrutinee,
                    scrut_ty,
                    base_key,
                    targets,
                    default,
                });
            }
            Frame::EmitBrIfEq {
                val,
                imm,
                ty,
                target,
            } => {
                debug_assert!(label_stack.contains(&target));
                ops.push(CfgOp::BrIfEq {
                    val,
                    imm,
                    ty,
                    target,
                });
            }
            Frame::EmitEdge { pred, succ } => {
                if block_has_phis(func, succ) {
                    ops.push(CfgOp::PhiMove { pred, succ });
                }
                if let Some(active) = resolve_active_label(&label_stack, succ) {
                    ops.push(CfgOp::Br(active));
                } else {
                    work.push(Frame::DoTree(rpo_of[succ.index()]));
                }
            }
            Frame::DoTree(bb_rpo) => {
                let bb = rpo[bb_rpo];
                let outer = &outer_merges[bb_rpo];
                let inner = &inner_merges[bb_rpo];
                let is_loop = loop_latches.contains_key(&bb_rpo);

                // Push post-outer-merge continuations in reverse order (LIFO).
                for &o_rpo in outer.iter().rev() {
                    let o_lbl = CfgLabel::Merge(rpo[o_rpo]);
                    work.push(Frame::DoTree(o_rpo));
                    work.push(Frame::EmitEnd(o_lbl));
                }

                if is_loop {
                    let loop_lbl = CfgLabel::Loop(bb);
                    work.push(Frame::EmitEnd(loop_lbl));
                    for &i_rpo in inner.iter().rev() {
                        let i_lbl = CfgLabel::Merge(rpo[i_rpo]);
                        work.push(Frame::DoTree(i_rpo));
                        work.push(Frame::EmitEnd(i_lbl));
                    }
                    work.push(Frame::DoNode(bb_rpo));
                    for &i_rpo in inner.iter() {
                        work.push(Frame::EmitBeginBlock(CfgLabel::Merge(rpo[i_rpo])));
                    }
                    work.push(Frame::EmitBeginLoop(loop_lbl));
                } else {
                    work.push(Frame::DoNode(bb_rpo));
                }

                for &o_rpo in outer.iter() {
                    work.push(Frame::EmitBeginBlock(CfgLabel::Merge(rpo[o_rpo])));
                }
            }
            Frame::DoNode(bb_rpo) => {
                let bb = rpo[bb_rpo];
                ops.push(CfgOp::BlockBody(bb));
                let term = terms[bb.index()].as_ref().expect("reachable block has term");
                match term {
                    Term::Return => ops.push(CfgOp::Return(bb)),
                    Term::TailCall => ops.push(CfgOp::TailCall(bb)),
                    Term::Trap => ops.push(CfgOp::Trap(bb)),
                    Term::Unreachable => ops.push(CfgOp::Unreachable),
                    Term::Resume => ops.push(CfgOp::Resume(bb)),
                    Term::CleanupRetUnwind => ops.push(CfgOp::CleanupRetUnwind(bb)),
                    Term::CatchSwitchRethrow => ops.push(CfgOp::CatchSwitchRethrow(bb)),
                    Term::Invoke {
                        normal_bb,
                        unwind_bb,
                    } => {
                        let if_lbl = CfgLabel::If(next_if_id);
                        next_if_id += 1;
                        work.push(Frame::EmitEnd(if_lbl));
                        work.push(Frame::EmitEdge {
                            pred: bb,
                            succ: *unwind_bb,
                        });
                        work.push(Frame::EmitElse(if_lbl));
                        work.push(Frame::EmitEdge {
                            pred: bb,
                            succ: *normal_bb,
                        });
                        work.push(Frame::EmitInvokeCheck { label: if_lbl, bb });
                    }
                    Term::Jump(target) => {
                        work.push(Frame::EmitEdge {
                            pred: bb,
                            succ: *target,
                        });
                    }
                    Term::Branch {
                        cond,
                        then_bb,
                        else_bb,
                    } => {
                        let if_lbl = CfgLabel::If(next_if_id);
                        next_if_id += 1;
                        work.push(Frame::EmitEnd(if_lbl));
                        work.push(Frame::EmitEdge {
                            pred: bb,
                            succ: *else_bb,
                        });
                        work.push(Frame::EmitElse(if_lbl));
                        work.push(Frame::EmitEdge {
                            pred: bb,
                            succ: *then_bb,
                        });
                        work.push(Frame::EmitBeginIf {
                            label: if_lbl,
                            cond: *cond,
                        });
                    }
                    Term::Switch {
                        scrutinee,
                        scrut_ty,
                        default_bb,
                        cases,
                    } => {
                        if let Some((base_key, span)) =
                            select_br_table_range(*scrut_ty, cases, opt_level)
                        {
                            // Collect distinct targets referenced by this switch.
                            let mut unique_targets: Vec<BlockId> = Vec::new();
                            let mut target_to_label: FxHashMap<BlockId, CfgLabel> =
                                FxHashMap::default();
                            let mut wrapped: Vec<(BlockId, CfgLabel)> = Vec::new();

                            let mut register_target = |t: BlockId| -> CfgLabel {
                                if let Some(&lbl) = target_to_label.get(&t) {
                                    return lbl;
                                }
                                unique_targets.push(t);
                                let direct = resolve_active_label(&label_stack, t);
                                let needs_wrapper = direct.is_none() || block_has_phis(func, t);
                                let lbl = if needs_wrapper {
                                    let sw_lbl = CfgLabel::SwitchCase(next_switch_case_id);
                                    next_switch_case_id += 1;
                                    wrapped.push((t, sw_lbl));
                                    sw_lbl
                                } else {
                                    direct.unwrap()
                                };
                                target_to_label.insert(t, lbl);
                                lbl
                            };

                            let default_lbl = register_target(*default_bb);
                            let mut table = vec![default_lbl; span];
                            for &(k, target) in cases {
                                let lbl = register_target(target);
                                let idx = if scrut_ty.int_bits() == Some(32) {
                                    (k as u32).wrapping_sub(base_key as u32) as usize
                                } else {
                                    (k as u64).wrapping_sub(base_key) as usize
                                };
                                if idx < span {
                                    table[idx] = lbl;
                                }
                            }

                            // Push wrapped target handlers in reverse order.
                            for &(t, sw_lbl) in wrapped.iter().rev() {
                                work.push(Frame::EmitEdge { pred: bb, succ: t });
                                work.push(Frame::EmitEnd(sw_lbl));
                            }
                            work.push(Frame::EmitBrTable {
                                scrutinee: *scrutinee,
                                scrut_ty: *scrut_ty,
                                base_key,
                                targets: table,
                                default: default_lbl,
                            });
                            for &(_, sw_lbl) in wrapped.iter() {
                                work.push(Frame::EmitBeginBlock(sw_lbl));
                            }
                        } else {
                            // Compact equality compare chain (`br_if` when target is directly
                            // reachable without phis, else `if { edge } end`), followed by default.
                            work.push(Frame::EmitEdge {
                                pred: bb,
                                succ: *default_bb,
                            });
                            for &(key, target) in cases.iter().rev() {
                                if !block_has_phis(func, target)
                                    && let Some(active) = resolve_active_label(&label_stack, target)
                                {
                                    work.push(Frame::EmitBrIfEq {
                                        val: *scrutinee,
                                        imm: key,
                                        ty: *scrut_ty,
                                        target: active,
                                    });
                                } else {
                                    let if_lbl = CfgLabel::If(next_if_id);
                                    next_if_id += 1;
                                    work.push(Frame::EmitEnd(if_lbl));
                                    work.push(Frame::EmitEdge {
                                        pred: bb,
                                        succ: target,
                                    });
                                    work.push(Frame::EmitBeginIfEq {
                                        label: if_lbl,
                                        val: *scrutinee,
                                        imm: key,
                                        ty: *scrut_ty,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    debug_assert!(
        label_stack.is_empty(),
        "structured CFG ended with non-empty label stack: {label_stack:?}"
    );

    Ok(StructuredCfg {
        ops,
        is_reducible: true,
        needs_state_local: false,
        max_label_depth,
        reachable_blocks: n,
    })
}

/// Minimal cut-set state-dispatch fallback for irreducible CFGs (`loop` / `block` / `br_table`).
///
/// For `n <= 64` blocks, emits a compact flat `br_table` dispatcher.
/// For `n > 64` blocks, emits an iterative binary-search dispatcher so Wasm
/// control-flow nesting depth stays `O(log n)`.
fn structurize_irreducible(
    func: &Function,
    rpo: &[BlockId],
    rpo_of: &[usize],
    terms: &[Option<Term>],
) -> StructuredCfg {
    let n = rpo.len();
    let mut ops = Vec::with_capacity(n * 8);
    let mut next_if_id: u32 = 0;

    let emit_irred_edge = |ops: &mut Vec<CfgOp>, pred: BlockId, succ: BlockId| {
        if block_has_phis(func, succ) {
            ops.push(CfgOp::PhiMove { pred, succ });
        }
        ops.push(CfgOp::SetState(rpo_of[succ.index()] as u32));
        ops.push(CfgOp::Br(CfgLabel::DispatchLoop));
    };

    let emit_irred_block =
        |ops: &mut Vec<CfgOp>, next_if_id: &mut u32, bb: BlockId, term: &Term| {
            ops.push(CfgOp::BlockBody(bb));
            match term {
                Term::Return => ops.push(CfgOp::Return(bb)),
                Term::TailCall => ops.push(CfgOp::TailCall(bb)),
                Term::Trap => ops.push(CfgOp::Trap(bb)),
                Term::Unreachable => ops.push(CfgOp::Unreachable),
                Term::Resume => ops.push(CfgOp::Resume(bb)),
                Term::CleanupRetUnwind => ops.push(CfgOp::CleanupRetUnwind(bb)),
                Term::CatchSwitchRethrow => ops.push(CfgOp::CatchSwitchRethrow(bb)),
                Term::Invoke {
                    normal_bb,
                    unwind_bb,
                } => {
                    let lbl = CfgLabel::If(*next_if_id);
                    *next_if_id += 1;
                    ops.push(CfgOp::InvokeCheck { label: lbl, bb });
                    emit_irred_edge(ops, bb, *normal_bb);
                    ops.push(CfgOp::Else(lbl));
                    emit_irred_edge(ops, bb, *unwind_bb);
                    ops.push(CfgOp::End(lbl));
                }
                Term::Jump(target) => emit_irred_edge(ops, bb, *target),
                Term::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let lbl = CfgLabel::If(*next_if_id);
                    *next_if_id += 1;
                    ops.push(CfgOp::BeginIf {
                        label: lbl,
                        cond: *cond,
                    });
                    emit_irred_edge(ops, bb, *then_bb);
                    ops.push(CfgOp::Else(lbl));
                    emit_irred_edge(ops, bb, *else_bb);
                    ops.push(CfgOp::End(lbl));
                }
                Term::Switch {
                    scrutinee,
                    scrut_ty,
                    default_bb,
                    cases,
                } => {
                    for &(key, target) in cases {
                        let lbl = CfgLabel::If(*next_if_id);
                        *next_if_id += 1;
                        ops.push(CfgOp::BeginIfEq {
                            label: lbl,
                            val: *scrutinee,
                            imm: key,
                            ty: *scrut_ty,
                        });
                        emit_irred_edge(ops, bb, target);
                        ops.push(CfgOp::End(lbl));
                    }
                    emit_irred_edge(ops, bb, *default_bb);
                }
            }
        };

    ops.push(CfgOp::SetState(0));
    ops.push(CfgOp::BeginLoop(CfgLabel::DispatchLoop));

    let max_label_depth = if n <= 64 {
        for i in (0..n).rev() {
            ops.push(CfgOp::BeginBlock(CfgLabel::DispatchCase(i as u32)));
        }
        ops.push(CfgOp::StateDispatch {
            num_blocks: n as u32,
        });
        for (i, &bb) in rpo.iter().enumerate() {
            ops.push(CfgOp::End(CfgLabel::DispatchCase(i as u32)));
            let term = terms[bb.index()].as_ref().expect("reachable block");
            emit_irred_block(&mut ops, &mut next_if_id, bb, term);
        }
        n + 2
    } else {
        // Iterative binary-search dispatch for large irreducible CFGs (depth O(log n)).
        enum DispatchWork {
            Range(usize, usize),
            EmitElse(CfgLabel),
            EmitEnd(CfgLabel),
        }
        let mut stack = vec![DispatchWork::Range(0, n)];
        let mut depth: usize = 1;
        let mut max_d: usize = 1;
        while let Some(item) = stack.pop() {
            match item {
                DispatchWork::EmitElse(lbl) => ops.push(CfgOp::Else(lbl)),
                DispatchWork::EmitEnd(lbl) => {
                    ops.push(CfgOp::End(lbl));
                    depth = depth.saturating_sub(1);
                }
                DispatchWork::Range(lo, hi) => {
                    if hi - lo <= 1 {
                        let bb = rpo[lo];
                        let term = terms[bb.index()].as_ref().expect("reachable block");
                        emit_irred_block(&mut ops, &mut next_if_id, bb, term);
                    } else {
                        let mid = lo + (hi - lo) / 2;
                        let lbl = CfgLabel::If(next_if_id);
                        next_if_id += 1;
                        ops.push(CfgOp::BeginIfStateLt {
                            label: lbl,
                            mid: mid as u32,
                        });
                        depth += 1;
                        max_d = max_d.max(depth);
                        stack.push(DispatchWork::EmitEnd(lbl));
                        stack.push(DispatchWork::Range(mid, hi));
                        stack.push(DispatchWork::EmitElse(lbl));
                        stack.push(DispatchWork::Range(lo, mid));
                    }
                }
            }
        }
        max_d + 2
    };

    ops.push(CfgOp::End(CfgLabel::DispatchLoop));
    ops.push(CfgOp::Unreachable);

    StructuredCfg {
        ops,
        is_reducible: false,
        needs_state_local: true,
        max_label_depth,
        reachable_blocks: n,
    }
}
