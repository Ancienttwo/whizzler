//! Instrumentation-mode PGO pass (`PgoInstrumentPass`) (`TS-1602`).
//!
//! Inserts lock-free, cache-line-padded sharded non-atomic `u64` counters on MST chord edges
//! into `.wz_pgo_cnt` (`DataSection::PgoCnt`), emits a pre-formatted `.wzpgo` v1 template +
//! patch-offset table into `.wz_pgo_meta` (`DataSection::PgoMeta`), and synthesizes a
//! self-contained `atexit` runtime flusher (`__wz_pgo_flush_<modhash>`) registered via
//! `DataSection::InitArray` (`SectionKind::InitArray`) that sums all shards, computes the
//! exact trailing 32-byte BLAKE3 checksum in pure WZIR, and writes a valid `.wzpgo` v1 file
//! to `WHIZZLER_PGO_OUT` with zero external runtime archive dependencies.

use wz_ir::{
    BlockId, ConstData, DataId, DataReloc, DataSection, FuncId, Function, FunctionBuilder,
    FunctionMeta, GlobalRef, ICmpPred, Inst, InstFlags, InstId, Linkage, Module, Opcode, Signature,
    StackSlot, TypeId, ValueFlags, ValueId, Visibility,
};
use wz_runtime::ContentCache;
use wz_runtime::pgo::{WZPGO_MAGIC, WzPgoKind, normalize_pgo_symbol};
use wz_target::{CallingConv, OptLevel, Os};

use crate::analysis::CfgInfo;
use crate::passes::pgo_util::{
    MstEdge, PGO_VIRTUAL_NODE, compute_mst_plan, compute_pgo_cfg_hash,
};
use crate::passes::util::replace_terminator_target;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PgoMode, PreservedAnalyses};

/// Number of cache-line-padded counter stripes (`S = 8`, indexed by `(sp >> 12) & 7`).
const PGO_SHARDS: usize = 8;

/// Instrumentation-mode PGO module pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct PgoInstrumentPass;

struct InstrumentedFnPlan {
    fid: FuncId,
    normalized_symbol: String,
    cfg_hash: u64,
    /// `(edge, global_counter_index)`
    chords: Vec<(MstEdge, u32)>,
}

impl ModulePass for PgoInstrumentPass {
    fn name(&self) -> &'static str {
        "pgo-instrument"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        _analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.pgo_mode != PgoMode::Record || !cfg.level.is_optimized() {
            return Ok(PreservedAnalyses::ALL);
        }
        // Idempotence guard: skip if this module already has a PGO flusher.
        if module
            .functions
            .iter()
            .any(|f| f.name.starts_with("__wz_pgo_flush_"))
        {
            return Ok(PreservedAnalyses::ALL);
        }

        // 1. Collect eligible functions and assign dense counter indices to their MST chords.
        let mut plans: Vec<InstrumentedFnPlan> = Vec::new();
        let mut total_counters: u32 = 0;

        for func in &module.functions {
            if !is_eligible_for_pgo_instrumentation(func) {
                continue;
            }
            let cfg_hash = compute_pgo_cfg_hash(func);
            let mst = compute_mst_plan(func);
            if mst.chord_edges.is_empty() {
                continue;
            }
            // Fail-closed pre-flight check: verify EVERY MST chord has a legal instrumentation
            // site before allocating counters or mutating `func` (zero silent zero-count chords!).
            let cfg_info = CfgInfo::compute(func);
            let all_instrumentable = mst
                .chord_edges
                .iter()
                .all(|&cidx| classify_chord_placement(func, &cfg_info, mst.all_edges[cidx]).is_some());
            if !all_instrumentable {
                continue;
            }
            let mut chords = Vec::with_capacity(mst.chord_edges.len());
            for &cidx in &mst.chord_edges {
                let edge = mst.all_edges[cidx];
                chords.push((edge, total_counters));
                total_counters += 1;
            }
            plans.push(InstrumentedFnPlan {
                fid: func.id,
                normalized_symbol: normalize_pgo_symbol(&func.name),
                cfg_hash,
                chords,
            });
        }

        if plans.is_empty() || total_counters == 0 {
            return Ok(PreservedAnalyses::ALL);
        }

        let target_triple = module.target.to_string();

        // Compute deterministic per-module hash tag so multiple CGUs linked together never collide.
        let mut mod_hasher = blake3::Hasher::new();
        mod_hasher.update(target_triple.as_bytes());
        for p in &plans {
            mod_hasher.update(p.normalized_symbol.as_bytes());
            mod_hasher.update(&p.cfg_hash.to_le_bytes());
        }
        let mod_hash_bytes = *mod_hasher.finalize().as_bytes();
        let mod_tag = format!(
            "{:016x}",
            u64::from_le_bytes(mod_hash_bytes[0..8].try_into().unwrap())
        );

        // 2. Allocate cache-line-padded sharded counter array in `.wz_pgo_cnt`.
        //    Layout: `PGO_SHARDS` stripes, each rounded up to a 64-byte cache-line multiple.
        let raw_stripe_bytes = (total_counters as usize) * 8;
        let stripe_bytes = ((raw_stripe_bytes.max(64)) + 63) & !63;
        let total_cnt_bytes = PGO_SHARDS * stripe_bytes;
        let cnt_did = module.add_data_object(
            format!("__wz_pgo_cnt_{mod_tag}"),
            64,
            DataSection::PgoCnt,
            vec![0u8; total_cnt_bytes],
        );
        module.data_objects[cnt_did.index()].linkage = Linkage::Internal;

        // 3. Instrument each eligible function with non-atomic sharded counter increments.
        for plan in &plans {
            if let Some(func) = module.defined_func_mut(plan.fid) {
                instrument_function(func, cnt_did, stripe_bytes as u64, &plan.chords);
            }
        }

        // 4. Build pre-formatted `.wzpgo` v1 payload template + patch offsets in `.wz_pgo_meta`.
        let (template_bytes, patch_offsets) =
            build_wzpgo_template(&target_triple, &plans, total_counters);
        let meta_did = module.add_data_object(
            format!("__wz_pgo_meta_{mod_tag}"),
            8,
            DataSection::PgoMeta,
            template_bytes.clone(),
        );
        module.data_objects[meta_did.index()].linkage = Linkage::Internal;

        let mut offs_bytes = Vec::with_capacity(patch_offsets.len() * 4);
        for off in &patch_offsets {
            offs_bytes.extend_from_slice(&off.to_le_bytes());
        }
        let offs_did = module.add_data_object(
            format!("__wz_pgo_offs_{mod_tag}"),
            4,
            DataSection::PgoMeta,
            offs_bytes,
        );
        module.data_objects[offs_did.index()].linkage = Linkage::Internal;

        // 5. Emit self-contained BLAKE3 helper, flusher (`atexit`), and `InitArray` ctor.
        emit_pgo_runtime_helpers(
            module,
            &mod_tag,
            cnt_did,
            meta_did,
            offs_did,
            total_counters,
            stripe_bytes as u64,
            template_bytes.len() as u64,
        );

        Ok(PreservedAnalyses::NONE)
    }
}

fn is_eligible_for_pgo_instrumentation(func: &Function) -> bool {
    if func.blocks.is_empty() || func.meta.cold {
        return false;
    }
    if func.sig.calling_conv == CallingConv::Naked || func.meta.calling_conv == CallingConv::Naked {
        return false;
    }
    if func.name.starts_with("__wz_pgo_") {
        return false;
    }
    if func.blocks.iter().all(|b| b.cold) {
        return false;
    }
    let has_normal_exit = func.blocks.iter().any(|b| {
        b.last_inst.is_valid()
            && matches!(
                func.insts.get(b.last_inst.index()).map(|i| i.op),
                Some(Opcode::Return | Opcode::TailCall)
            )
    });
    if !has_normal_exit {
        return false;
    }
    let bb0_first = func.blocks[0].first_inst;
    if bb0_first.is_valid()
        && func
            .insts
            .get(bb0_first.index())
            .is_some_and(|i| i.op.is_eh_pad())
    {
        return false;
    }
    true
}

#[derive(Copy, Clone, Debug)]
enum ChordPlacement {
    VirtualEntry,
    VirtualExit(BlockId),
    BeforePredTerm(BlockId),
    InSuccAfterPhisAndPads(BlockId),
    SplitEdge(BlockId, BlockId),
}

/// Determines the exact legal instrumentation site for an MST chord `edge`, or `None` if the
/// edge cannot be soundly instrumented (e.g. shared multi-predecessor EH pad or `CatchSwitch`).
fn classify_chord_placement(
    func: &Function,
    cfg: &CfgInfo,
    edge: MstEdge,
) -> Option<ChordPlacement> {
    if edge.src == PGO_VIRTUAL_NODE {
        return func.blocks[0]
            .first_inst
            .is_valid()
            .then_some(ChordPlacement::VirtualEntry);
    }
    if edge.dst == PGO_VIRTUAL_NODE {
        let u = BlockId::new(edge.src);
        return func.blocks[u.index()]
            .last_inst
            .is_valid()
            .then_some(ChordPlacement::VirtualExit(u));
    }

    let u = BlockId::new(edge.src);
    let v = BlockId::new(edge.dst);
    let u_succs = cfg.succs(u);
    let v_preds = cfg.preds(v);
    let u_term_id = func.blocks[u.index()].last_inst;
    if !u_term_id.is_valid() {
        return None;
    }
    let u_term = func.insts[u_term_id.index()];
    let v_first = func.blocks[v.index()].first_inst;
    let v_first_op = v_first
        .is_valid()
        .then(|| func.insts[v_first.index()].op);
    let v_starts_eh = v_first_op.is_some_and(|op| op.is_eh_pad() || op == Opcode::CatchSwitch);

    if u_succs.len() == 1 && u_term.op != Opcode::Invoke {
        Some(ChordPlacement::BeforePredTerm(u))
    } else if v_preds.len() == 1 && v_first_op != Some(Opcode::CatchSwitch) {
        // Covers both ordinary single-pred blocks AND single-pred EH pads (`LandingPad`,
        // `CleanupPad`, `CatchPad`) by placing the bump immediately after leading Phis + EH pad.
        let anchor = first_non_phi_or_eh_pad_inst(func, v);
        anchor
            .is_valid()
            .then_some(ChordPlacement::InSuccAfterPhisAndPads(v))
    } else if !v_starts_eh && matches!(u_term.op, Opcode::Branch | Opcode::Switch) {
        Some(ChordPlacement::SplitEdge(u, v))
    } else if !v_starts_eh && u_term.op == Opcode::Invoke {
        // Legal to split an `Invoke` normal critical edge (`ops[0] == v` and `ops[1] != v`).
        let ops = func.inst_raw_operands(&u_term);
        if ops.first().copied() == Some(v.raw()) && ops.get(1).copied() != Some(v.raw()) {
            Some(ChordPlacement::SplitEdge(u, v))
        } else {
            None
        }
    } else {
        None
    }
}

/// Inserts lock-free sharded `u64` counter increments on each MST chord edge in `func`.
fn instrument_function(
    func: &mut Function,
    cnt_did: DataId,
    stripe_bytes: u64,
    chords: &[(MstEdge, u32)],
) {
    let cfg = CfgInfo::compute(func);

    // Pre-compute every chord's placement against the original CFG before splitting any edges.
    let placements: Vec<(ChordPlacement, u32)> = chords
        .iter()
        .map(|&(edge, cidx)| {
            let p = classify_chord_placement(func, &cfg, edge)
                .expect("pre-flight check guarantees every chord is instrumentable");
            (p, cidx)
        })
        .collect();

    // Allocate a tiny 8-byte stack probe slot to derive a thread-local stripe index
    // `(sp >> 12) & (PGO_SHARDS - 1)` without atomics or TLS relocations.
    let probe_slot = func.create_slot(StackSlot {
        size: 8,
        align: 8,
        addr_taken: true,
        name: None,
    });

    // Emit `stripe_base` once at the start of `bb0` (before any loop!).
    let bb0_anchor = func.blocks[0].first_inst;
    let stripe_base = emit_stripe_base_before(func, bb0_anchor, probe_slot, cnt_did, stripe_bytes);

    for (placement, cidx) in placements {
        let byte_off = u64::from(cidx) * 8;
        match placement {
            ChordPlacement::VirtualEntry => {
                emit_counter_bump_before(func, bb0_anchor, stripe_base, byte_off);
            }
            ChordPlacement::VirtualExit(u) | ChordPlacement::BeforePredTerm(u) => {
                let u_term = func.blocks[u.index()].last_inst;
                debug_assert!(u_term.is_valid());
                emit_counter_bump_before(func, u_term, stripe_base, byte_off);
            }
            ChordPlacement::InSuccAfterPhisAndPads(v) => {
                let insert_before = first_non_phi_or_eh_pad_inst(func, v);
                debug_assert!(insert_before.is_valid());
                emit_counter_bump_before(func, insert_before, stripe_base, byte_off);
            }
            ChordPlacement::SplitEdge(u, v) => {
                let tramp = func.create_block();
                func.blocks[tramp.index()].region = func.blocks[u.index()].region;
                func.blocks[tramp.index()].cold = func.blocks[v.index()].cold;

                let (j_start, j_len) = func.push_operands(&[v.raw()]);
                let jump_id = func.append_inst(
                    tramp,
                    Inst {
                        op: Opcode::Jump,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: j_start,
                        ops_len: j_len,
                        aux: 0,
                    },
                );
                emit_counter_bump_before(func, jump_id, stripe_base, byte_off);
                replace_terminator_target(func, u, v, tramp);
                rename_phi_pred_simple(func, v, u, tramp);
            }
        }
    }

    func.recompute_cfg();
}

fn first_non_phi_or_eh_pad_inst(func: &Function, bb: BlockId) -> InstId {
    let mut cur = func.blocks[bb.index()].first_inst;
    while cur.is_valid() {
        let op = func.insts[cur.index()].op;
        if op != Opcode::Phi && !op.is_eh_pad() {
            return cur;
        }
        cur = func.inst_links[cur.index()].next;
    }
    func.blocks[bb.index()].last_inst
}

fn rename_phi_pred_simple(func: &mut Function, bb: BlockId, old_pred: BlockId, new_pred: BlockId) {
    let mut cur = func.blocks[bb.index()].first_inst;
    while cur.is_valid() {
        let inst = func.insts[cur.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let start = inst.ops_start as usize;
        let len = inst.ops_len as usize;
        let mut i = 0;
        while i + 1 < len {
            if func.operand_pool[start + i] == old_pred.raw() {
                func.operand_pool[start + i] = new_pred.raw();
            }
            i += 2;
        }
        cur = func.inst_links[cur.index()].next;
    }
}

fn insert_val_inst_before(
    func: &mut Function,
    anchor: InstId,
    op: Opcode,
    ty: TypeId,
    operands: &[u32],
    aux: u16,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(operands);
    let est_iid = func.insts.len() as u32;
    let res = func.alloc_value(est_iid, ty, ValueFlags::NONE);
    let iid = func.insert_inst_before(
        anchor,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn insert_const_i64_before(func: &mut Function, anchor: InstId, val: u64) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(u128::from(val)));
    let est_iid = func.insts.len() as u32;
    let res = func.alloc_value(est_iid, TypeId::I64, ValueFlags::NONE);
    let iid = func.insert_inst_before(
        anchor,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: res,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn emit_stripe_base_before(
    func: &mut Function,
    anchor: InstId,
    probe_slot: wz_ir::SlotId,
    cnt_did: DataId,
    stripe_bytes: u64,
) -> ValueId {
    let sp_ptr = insert_val_inst_before(
        func,
        anchor,
        Opcode::AddrOfSlot,
        TypeId::PTR,
        &[probe_slot.raw()],
        0,
    );
    let sp_int = insert_val_inst_before(
        func,
        anchor,
        Opcode::PtrToInt,
        TypeId::I64,
        &[sp_ptr.raw()],
        0,
    );
    let c12 = insert_const_i64_before(func, anchor, 12);
    let shifted = insert_val_inst_before(
        func,
        anchor,
        Opcode::LShr,
        TypeId::I64,
        &[sp_int.raw(), c12.raw()],
        0,
    );
    let cmask = insert_const_i64_before(func, anchor, (PGO_SHARDS - 1) as u64);
    let shard = insert_val_inst_before(
        func,
        anchor,
        Opcode::And,
        TypeId::I64,
        &[shifted.raw(), cmask.raw()],
        0,
    );
    let cstride = insert_const_i64_before(func, anchor, stripe_bytes);
    let shard_off = insert_val_inst_before(
        func,
        anchor,
        Opcode::Mul,
        TypeId::I64,
        &[shard.raw(), cstride.raw()],
        0,
    );
    let base_glob = insert_val_inst_before(
        func,
        anchor,
        Opcode::AddrOfGlobal,
        TypeId::PTR,
        &[cnt_did.raw()],
        0,
    );
    insert_val_inst_before(
        func,
        anchor,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[base_glob.raw(), shard_off.raw()],
        0,
    )
}

/// Emits a non-atomic `u64` counter increment `*(u64*)(stripe_base + byte_off) += 1`.
fn emit_counter_bump_before(
    func: &mut Function,
    anchor: InstId,
    stripe_base: ValueId,
    byte_off: u64,
) {
    let ptr = if byte_off == 0 {
        stripe_base
    } else {
        let coff = insert_const_i64_before(func, anchor, byte_off);
        insert_val_inst_before(
            func,
            anchor,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[stripe_base.raw(), coff.raw()],
            0,
        )
    };
    let cur = insert_val_inst_before(func, anchor, Opcode::Load, TypeId::I64, &[ptr.raw(), 8], 0);
    let one = insert_const_i64_before(func, anchor, 1);
    let next = insert_val_inst_before(
        func,
        anchor,
        Opcode::Add,
        TypeId::I64,
        &[cur.raw(), one.raw()],
        0,
    );
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), next.raw(), 8]);
    func.insert_inst_before(
        anchor,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

/// Pre-serializes the `.wzpgo` v1 payload template (everything before the trailing 32-byte
/// BLAKE3 checksum) and records the exact byte offset of each counter `0..total_counters`.
fn build_wzpgo_template(
    target_triple: &str,
    plans: &[InstrumentedFnPlan],
    total_counters: u32,
) -> (Vec<u8>, Vec<u32>) {
    let mut sorted_indices: Vec<usize> = (0..plans.len()).collect();
    sorted_indices.sort_by(|&a, &b| {
        plans[a]
            .normalized_symbol
            .cmp(&plans[b].normalized_symbol)
            .then(plans[a].cfg_hash.cmp(&plans[b].cfg_hash))
    });

    let mut buf = Vec::with_capacity(256 + (total_counters as usize) * 16);
    let mut patch_offsets = vec![0u32; total_counters as usize];

    buf.extend_from_slice(&WZPGO_MAGIC);
    buf.push(WzPgoKind::Instr as u8);
    buf.extend_from_slice(&(target_triple.len() as u32).to_le_bytes());
    buf.extend_from_slice(target_triple.as_bytes());

    buf.extend_from_slice(&(sorted_indices.len() as u32).to_le_bytes());
    for idx in sorted_indices {
        let p = &plans[idx];
        buf.extend_from_slice(&(p.normalized_symbol.len() as u32).to_le_bytes());
        buf.extend_from_slice(p.normalized_symbol.as_bytes());
        buf.extend_from_slice(&p.cfg_hash.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // entry_count (reconstructed via MST Kirchhoff)
        buf.extend_from_slice(&0u32.to_le_bytes()); // block_counts len = 0 (raw MST chord record)

        let mut sorted_chords = p.chords.clone();
        sorted_chords.sort_by_key(|&(e, _)| (e.src, e.dst));
        buf.extend_from_slice(&(sorted_chords.len() as u32).to_le_bytes());
        for (edge, cidx) in sorted_chords {
            buf.extend_from_slice(&edge.src.to_le_bytes());
            buf.extend_from_slice(&edge.dst.to_le_bytes());
            patch_offsets[cidx as usize] = buf.len() as u32;
            buf.extend_from_slice(&0u64.to_le_bytes());
        }
    }
    buf.extend_from_slice(&0u32.to_le_bytes()); // sample_records len = 0

    (buf, patch_offsets)
}

fn declare_or_find_c_extern(module: &mut Module, name: &str, sig: Signature) -> FuncId {
    for ef in &module.extern_funcs {
        if ef.name == name {
            return ef.id;
        }
    }
    for f in &module.functions {
        if f.name == name {
            return f.id;
        }
    }
    module.declare_extern_func(name, sig)
}

/// Emits portable C-ABI helpers into `module`:
/// 1. `__wz_pgo_b3c_<tag>` (BLAKE3 block compression)
/// 2. `__wz_pgo_b3_<tag>` (arbitrary-length standard BLAKE3)
/// 3. `__wz_pgo_flush_<tag>` (`atexit` handler summing shards and writing `.wzpgo` v1)
/// 4. `__wz_pgo_init_<tag>` registered in `DataSection::InitArray` (`atexit(__wz_pgo_flush)`)
#[allow(clippy::too_many_arguments)]
fn emit_pgo_runtime_helpers(
    module: &mut Module,
    mod_tag: &str,
    cnt_did: DataId,
    meta_did: DataId,
    offs_did: DataId,
    total_counters: u32,
    stripe_bytes: u64,
    payload_len: u64,
) {
    let getenv_fid = declare_or_find_c_extern(
        module,
        "getenv",
        Signature::new(vec![TypeId::PTR], vec![TypeId::PTR], CallingConv::C),
    );
    let malloc_fid = declare_or_find_c_extern(
        module,
        "malloc",
        Signature::new(vec![TypeId::I64], vec![TypeId::PTR], CallingConv::C),
    );
    let free_fid = declare_or_find_c_extern(
        module,
        "free",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
    );
    let fopen_fid = declare_or_find_c_extern(
        module,
        "fopen",
        Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::PTR],
            CallingConv::C,
        ),
    );
    let fwrite_fid = declare_or_find_c_extern(
        module,
        "fwrite",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::C,
        ),
    );
    let fclose_fid = declare_or_find_c_extern(
        module,
        "fclose",
        Signature::new(vec![TypeId::PTR], vec![TypeId::I32], CallingConv::C),
    );
    let atexit_fid = declare_or_find_c_extern(
        module,
        "atexit",
        Signature::new(vec![TypeId::PTR], vec![TypeId::I32], CallingConv::C),
    );
    let getpid_name = if module.target.os == Os::Windows {
        "_getpid"
    } else {
        "getpid"
    };
    let getpid_fid = declare_or_find_c_extern(
        module,
        getpid_name,
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );

    let env_name_did = add_internal_rodata(
        module,
        format!("__wz_pgo_env_{mod_tag}"),
        b"WHIZZLER_PGO_OUT\0".to_vec(),
    );
    let mode_ab_did = add_internal_rodata(
        module,
        format!("__wz_pgo_mode_{mod_tag}"),
        b"ab\0".to_vec(),
    );
    // Directory mode filename: `<dir>/shard_<mod_tag>_<pid_hex8>.wzpgo` so concurrent processes
    // never interleave writes into the same shard file.
    let shard_prefix = format!("shard_{mod_tag}_");
    let shard_prefix_len = shard_prefix.len() as u64;
    let shard_prefix_did = add_internal_rodata(
        module,
        format!("__wz_pgo_pre_{mod_tag}"),
        shard_prefix.into_bytes(),
    );
    let shard_ext_did = add_internal_rodata(
        module,
        format!("__wz_pgo_ext_{mod_tag}"),
        b".wzpgo\0".to_vec(),
    );
    let hex_digits_did = add_internal_rodata(
        module,
        format!("__wz_pgo_hex_{mod_tag}"),
        b"0123456789abcdef".to_vec(),
    );

    let iv_words: [u32; 8] = [
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB,
        0x5BE0CD19,
    ];
    let mut iv_bytes = Vec::with_capacity(32);
    for w in iv_words {
        iv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let iv_did = add_internal_rodata_aligned(module, format!("__wz_pgo_b3iv_{mod_tag}"), 4, iv_bytes);

    let compress_fid = emit_blake3_compress_fn(module, mod_tag);
    let blake3_fid = emit_blake3_hash_fn(module, mod_tag, iv_did, compress_fid);
    let flush_fid = emit_flush_fn(
        module,
        mod_tag,
        cnt_did,
        meta_did,
        offs_did,
        env_name_did,
        mode_ab_did,
        shard_prefix_did,
        shard_prefix_len,
        shard_ext_did,
        hex_digits_did,
        total_counters,
        stripe_bytes,
        payload_len,
        getenv_fid,
        getpid_fid,
        malloc_fid,
        free_fid,
        fopen_fid,
        fwrite_fid,
        fclose_fid,
        blake3_fid,
    );
    let init_fid = emit_init_fn(module, mod_tag, flush_fid, atexit_fid);

    let init_slot_did = module.add_data_object(
        format!("__wz_pgo_ctor_{mod_tag}"),
        8,
        DataSection::InitArray,
        vec![0u8; 8],
    );
    module.data_objects[init_slot_did.index()].linkage = Linkage::Internal;
    module.data_objects[init_slot_did.index()]
        .relocs
        .push(DataReloc::abs_ptr(0, GlobalRef::Func(init_fid), 0));
}

fn add_internal_rodata(module: &mut Module, name: String, bytes: Vec<u8>) -> DataId {
    add_internal_rodata_aligned(module, name, 1, bytes)
}

fn add_internal_rodata_aligned(
    module: &mut Module,
    name: String,
    align: u32,
    bytes: Vec<u8>,
) -> DataId {
    let did = module.add_data_object(name, align, DataSection::Rodata, bytes);
    module.data_objects[did.index()].linkage = Linkage::Internal;
    did
}

fn make_helper_meta(module: &Module) -> FunctionMeta {
    let mut meta = FunctionMeta::new(module.target.features);
    meta.calling_conv = CallingConv::C;
    meta.linkage = Linkage::Internal;
    meta.visibility = Visibility::Default;
    meta.opt_level = OptLevel::Default;
    meta.cold = true;
    meta.no_inline = true;
    meta
}

/// Emits standard BLAKE3 `compress(cv_ptr, blk_ptr, counter_u64, block_len_u32, flags_u32, out_ptr)`.
fn emit_blake3_compress_fn(module: &mut Module, mod_tag: &str) -> FuncId {
    let sig = Signature::new(
        vec![
            TypeId::PTR,
            TypeId::PTR,
            TypeId::I64,
            TypeId::I32,
            TypeId::I32,
            TypeId::PTR,
        ],
        vec![],
        CallingConv::C,
    );
    let meta = make_helper_meta(module);
    let fid = module.define_function(format!("__wz_pgo_b3c_{mod_tag}"), sig, Some(meta));
    let func = module.defined_func_mut(fid).unwrap();
    let mut fb = FunctionBuilder::new(func);

    let bb = fb.create_block();
    fb.switch_to_block(bb);

    let cv_ptr = fb.param(0);
    let blk_ptr = fb.param(1);
    let counter = fb.param(2);
    let blk_len = fb.param(3);
    let flags = fb.param(4);
    let out_ptr = fb.param(5);

    let mut cv = [ValueId::INVALID; 8];
    for (i, slot) in cv.iter_mut().enumerate() {
        let p = ptr_off_const(&mut fb, cv_ptr, (i * 4) as u64);
        *slot = fb.load(p, TypeId::I32, 4);
    }

    let mut m = [ValueId::INVALID; 16];
    for (i, slot) in m.iter_mut().enumerate() {
        let p = ptr_off_const(&mut fb, blk_ptr, (i * 4) as u64);
        *slot = fb.load(p, TypeId::I32, 4);
    }

    let iv = [0x6A09E667u32, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A];
    let ctr_lo = fb.cast(Opcode::Trunc, counter, TypeId::I32);
    let c32 = fb.const_int(TypeId::I64, 32);
    let ctr_hi64 = fb.binop(Opcode::LShr, InstFlags::NONE, counter, c32);
    let ctr_hi = fb.cast(Opcode::Trunc, ctr_hi64, TypeId::I32);

    let mut s = [ValueId::INVALID; 16];
    s[..8].copy_from_slice(&cv);
    for i in 0..4 {
        s[8 + i] = fb.const_int(TypeId::I32, u128::from(iv[i]));
    }
    s[12] = ctr_lo;
    s[13] = ctr_hi;
    s[14] = blk_len;
    s[15] = flags;

    const MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

    fn rotr32(fb: &mut FunctionBuilder<'_>, x: ValueId, r: u32) -> ValueId {
        let cr = fb.const_int(TypeId::I32, u128::from(r));
        let cl = fb.const_int(TypeId::I32, u128::from(32 - r));
        let hi = fb.binop(Opcode::LShr, InstFlags::NONE, x, cr);
        let lo = fb.binop(Opcode::Shl, InstFlags::NONE, x, cl);
        fb.binop(Opcode::Or, InstFlags::NONE, hi, lo)
    }

    #[allow(clippy::too_many_arguments)]
    fn g_step(
        fb: &mut FunctionBuilder<'_>,
        s: &mut [ValueId; 16],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        mx: ValueId,
        my: ValueId,
    ) {
        let t = fb.add(s[a], s[b]);
        s[a] = fb.add(t, mx);
        let t = fb.binop(Opcode::Xor, InstFlags::NONE, s[d], s[a]);
        s[d] = rotr32(fb, t, 16);
        s[c] = fb.add(s[c], s[d]);
        let t = fb.binop(Opcode::Xor, InstFlags::NONE, s[b], s[c]);
        s[b] = rotr32(fb, t, 12);
        let t = fb.add(s[a], s[b]);
        s[a] = fb.add(t, my);
        let t = fb.binop(Opcode::Xor, InstFlags::NONE, s[d], s[a]);
        s[d] = rotr32(fb, t, 8);
        s[c] = fb.add(s[c], s[d]);
        let t = fb.binop(Opcode::Xor, InstFlags::NONE, s[b], s[c]);
        s[b] = rotr32(fb, t, 7);
    }

    for round in 0..7 {
        g_step(&mut fb, &mut s, 0, 4, 8, 12, m[0], m[1]);
        g_step(&mut fb, &mut s, 1, 5, 9, 13, m[2], m[3]);
        g_step(&mut fb, &mut s, 2, 6, 10, 14, m[4], m[5]);
        g_step(&mut fb, &mut s, 3, 7, 11, 15, m[6], m[7]);

        g_step(&mut fb, &mut s, 0, 5, 10, 15, m[8], m[9]);
        g_step(&mut fb, &mut s, 1, 6, 11, 12, m[10], m[11]);
        g_step(&mut fb, &mut s, 2, 7, 8, 13, m[12], m[13]);
        g_step(&mut fb, &mut s, 3, 4, 9, 14, m[14], m[15]);

        if round < 6 {
            let prev = m;
            for i in 0..16 {
                m[i] = prev[MSG_PERM[i]];
            }
        }
    }

    for i in 0..8 {
        let lo = fb.binop(Opcode::Xor, InstFlags::NONE, s[i], s[i + 8]);
        let hi = fb.binop(Opcode::Xor, InstFlags::NONE, s[i + 8], cv[i]);
        let p_lo = ptr_off_const(&mut fb, out_ptr, (i * 4) as u64);
        let p_hi = ptr_off_const(&mut fb, out_ptr, ((i + 8) * 4) as u64);
        fb.store(p_lo, lo, 4);
        fb.store(p_hi, hi, 4);
    }
    fb.ret(&[]);
    fb.finish();
    fid
}

/// Emits full arbitrary-length standard BLAKE3 `hash(input_ptr, input_len, out32_ptr)`.
fn emit_blake3_hash_fn(
    module: &mut Module,
    mod_tag: &str,
    iv_did: DataId,
    compress_fid: FuncId,
) -> FuncId {
    let sig = Signature::new(
        vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
        vec![],
        CallingConv::C,
    );
    let meta = make_helper_meta(module);
    let fid = module.define_function(format!("__wz_pgo_b3_{mod_tag}"), sig, Some(meta));
    let func = module.defined_func_mut(fid).unwrap();
    let mut fb = FunctionBuilder::new(func);

    let cv_stack_slot = fb.create_slot(54 * 32, 8);
    let blk_slot = fb.create_slot(64, 8);
    let cv_cur_slot = fb.create_slot(32, 8);
    let out64_slot = fb.create_slot(64, 8);
    let stack_len_slot = fb.create_slot(8, 8);

    let bb_entry = fb.create_block();
    let bb_chunk_hdr = fb.create_block();
    let bb_blk_hdr = fb.create_block();
    let bb_blk_body = fb.create_block();
    let bb_zero_hdr = fb.create_block();
    let bb_zero_body = fb.create_block();
    let bb_copy_hdr = fb.create_block();
    let bb_copy_body = fb.create_block();
    let bb_blk_compress = fb.create_block();
    let bb_chunk_after = fb.create_block();
    let bb_single_ret = fb.create_block();
    let bb_nonlast_check = fb.create_block();
    let bb_merge_loop = fb.create_block();
    let bb_merge_body = fb.create_block();
    let bb_push_cv = fb.create_block();
    let bb_final_loop = fb.create_block();
    let bb_final_body = fb.create_block();
    let bb_done = fb.create_block();

    let inp_ptr = fb.param(0);
    let inp_len = fb.param(1);
    let out32_ptr = fb.param(2);

    // bb_entry
    fb.switch_to_block(bb_entry);
    let c0 = fb.const_int(TypeId::I64, 0);
    let c1 = fb.const_int(TypeId::I64, 1);
    let c64 = fb.const_int(TypeId::I64, 64);
    let c1024 = fb.const_int(TypeId::I64, 1024);
    let c1023 = fb.const_int(TypeId::I64, 1023);
    let c63 = fb.const_int(TypeId::I64, 63);
    let c32_64 = fb.const_int(TypeId::I64, 32);
    let cv_stack_p = fb.addr_of_slot(cv_stack_slot);
    let blk_p = fb.addr_of_slot(blk_slot);
    let cv_cur_p = fb.addr_of_slot(cv_cur_slot);
    let out64_p = fb.addr_of_slot(out64_slot);
    let slen_p = fb.addr_of_slot(stack_len_slot);
    let iv_p = fb.addr_of_data(iv_did);
    fb.store(slen_p, c0, 8);

    let is_empty = fb.icmp(ICmpPred::Eq, inp_len, c0);
    let len_plus = fb.add(inp_len, c1023);
    let c10 = fb.const_int(TypeId::I64, 10);
    let div_chunks = fb.binop(Opcode::LShr, InstFlags::NONE, len_plus, c10);
    let num_chunks = fb.select(is_empty, c1, div_chunks);
    let is_single = fb.icmp(ICmpPred::Eq, num_chunks, c1);
    fb.jump(bb_chunk_hdr);

    // bb_chunk_hdr
    fb.switch_to_block(bb_chunk_hdr);
    let (chunk_phi, chunk_idx) = fb.phi(TypeId::I64, &[(bb_entry, c0)]);
    let chunk_start = fb.mul(chunk_idx, c1024);
    let rem_total = fb.sub(inp_len, chunk_start);
    let rem_gt = fb.icmp(ICmpPred::Ugt, rem_total, c1024);
    let chunk_rem = fb.select(rem_gt, c1024, rem_total);
    emit_copy_32(&mut fb, iv_p, cv_cur_p);
    let cre_zero = fb.icmp(ICmpPred::Eq, chunk_rem, c0);
    let cre_plus = fb.add(chunk_rem, c63);
    let c6 = fb.const_int(TypeId::I64, 6);
    let div_blks = fb.binop(Opcode::LShr, InstFlags::NONE, cre_plus, c6);
    let num_blocks = fb.select(cre_zero, c1, div_blks);
    fb.jump(bb_blk_hdr);

    // bb_blk_hdr
    fb.switch_to_block(bb_blk_hdr);
    let (b_phi, b_idx) = fb.phi(TypeId::I64, &[(bb_chunk_hdr, c0)]);
    let b_done = fb.icmp(ICmpPred::Uge, b_idx, num_blocks);
    fb.branch(b_done, bb_chunk_after, bb_blk_body);

    // bb_blk_body
    fb.switch_to_block(bb_blk_body);
    let b_off_in_chunk = fb.mul(b_idx, c64);
    let b_rem = fb.sub(chunk_rem, b_off_in_chunk);
    let b_gt = fb.icmp(ICmpPred::Ugt, b_rem, c64);
    let b_len = fb.select(b_gt, c64, b_rem);
    let b_abs_off = fb.add(chunk_start, b_off_in_chunk);
    fb.jump(bb_zero_hdr);

    // bb_zero_hdr / body
    fb.switch_to_block(bb_zero_hdr);
    let (z_phi, zi) = fb.phi(TypeId::I64, &[(bb_blk_body, c0)]);
    let z_done = fb.icmp(ICmpPred::Uge, zi, c64);
    fb.branch(z_done, bb_copy_hdr, bb_zero_body);

    fb.switch_to_block(bb_zero_body);
    let zp = fb.ptr_offset(blk_p, zi);
    fb.store(zp, c0, 8);
    let c8 = fb.const_int(TypeId::I64, 8);
    let zi_next = fb.add(zi, c8);
    fb.jump(bb_zero_hdr);

    // bb_copy_hdr / body
    fb.switch_to_block(bb_copy_hdr);
    let (c_phi, ci) = fb.phi(TypeId::I64, &[(bb_zero_hdr, c0)]);
    let c_done = fb.icmp(ICmpPred::Uge, ci, b_len);
    fb.branch(c_done, bb_blk_compress, bb_copy_body);

    fb.switch_to_block(bb_copy_body);
    let src_off = fb.add(b_abs_off, ci);
    let sp = fb.ptr_offset(inp_ptr, src_off);
    let dp = fb.ptr_offset(blk_p, ci);
    let byte_v = fb.load(sp, TypeId::I8, 1);
    fb.store(dp, byte_v, 1);
    let ci_next = fb.add(ci, c1);
    fb.jump(bb_copy_hdr);

    // bb_blk_compress
    fb.switch_to_block(bb_blk_compress);
    let is_first_b = fb.icmp(ICmpPred::Eq, b_idx, c0);
    let b_next = fb.add(b_idx, c1);
    let is_last_b = fb.icmp(ICmpPred::Eq, b_next, num_blocks);
    let c0_32 = fb.const_int(TypeId::I32, 0);
    let f_start_v = fb.const_int(TypeId::I32, 1);
    let f_end_v = fb.const_int(TypeId::I32, 2);
    let f_root_v = fb.const_int(TypeId::I32, 8);
    let f1 = fb.select(is_first_b, f_start_v, c0_32);
    let f2 = fb.select(is_last_b, f_end_v, c0_32);
    let is_single_last = fb.binop(Opcode::And, InstFlags::NONE, is_single, is_last_b);
    let f3 = fb.select(is_single_last, f_root_v, c0_32);
    let f12 = fb.binop(Opcode::Or, InstFlags::NONE, f1, f2);
    let b_flags = fb.binop(Opcode::Or, InstFlags::NONE, f12, f3);
    let b_len32 = fb.cast(Opcode::Trunc, b_len, TypeId::I32);
    fb.call(
        compress_fid,
        &[cv_cur_p, blk_p, chunk_idx, b_len32, b_flags, out64_p],
        TypeId::VOID,
        None,
        None,
    );
    emit_copy_32(&mut fb, out64_p, cv_cur_p);
    fb.jump(bb_blk_hdr);

    // bb_chunk_after
    fb.switch_to_block(bb_chunk_after);
    fb.branch(is_single, bb_single_ret, bb_nonlast_check);

    fb.switch_to_block(bb_single_ret);
    emit_copy_32(&mut fb, cv_cur_p, out32_ptr);
    fb.ret(&[]);

    fb.switch_to_block(bb_nonlast_check);
    let chunk_next = fb.add(chunk_idx, c1);
    let is_last_chunk = fb.icmp(ICmpPred::Eq, chunk_next, num_chunks);
    fb.branch(is_last_chunk, bb_final_loop, bb_merge_loop);

    // bb_merge_loop
    fb.switch_to_block(bb_merge_loop);
    let (tot_phi, total_c) = fb.phi(TypeId::I64, &[(bb_nonlast_check, chunk_next)]);
    let bit0 = fb.binop(Opcode::And, InstFlags::NONE, total_c, c1);
    let is_even = fb.icmp(ICmpPred::Eq, bit0, c0);
    fb.branch(is_even, bb_merge_body, bb_push_cv);

    fb.switch_to_block(bb_merge_body);
    let slen = fb.load(slen_p, TypeId::I64, 8);
    let slen_dec = fb.sub(slen, c1);
    fb.store(slen_p, slen_dec, 8);
    let stack_off = fb.mul(slen_dec, c32_64);
    let top_p = fb.ptr_offset(cv_stack_p, stack_off);
    emit_copy_32(&mut fb, top_p, blk_p);
    let blk_hi_p = ptr_off_const(&mut fb, blk_p, 32);
    emit_copy_32(&mut fb, cv_cur_p, blk_hi_p);
    let c64_32 = fb.const_int(TypeId::I32, 64);
    let f_parent = fb.const_int(TypeId::I32, 4);
    fb.call(
        compress_fid,
        &[iv_p, blk_p, c0, c64_32, f_parent, out64_p],
        TypeId::VOID,
        None,
        None,
    );
    emit_copy_32(&mut fb, out64_p, cv_cur_p);
    let total_half = fb.binop(Opcode::LShr, InstFlags::NONE, total_c, c1);
    fb.jump(bb_merge_loop);

    fb.switch_to_block(bb_push_cv);
    let slen2 = fb.load(slen_p, TypeId::I64, 8);
    let push_off = fb.mul(slen2, c32_64);
    let push_p = fb.ptr_offset(cv_stack_p, push_off);
    emit_copy_32(&mut fb, cv_cur_p, push_p);
    let slen_inc = fb.add(slen2, c1);
    fb.store(slen_p, slen_inc, 8);
    fb.jump(bb_chunk_hdr);

    // bb_final_loop
    fb.switch_to_block(bb_final_loop);
    let f_slen = fb.load(slen_p, TypeId::I64, 8);
    let f_done = fb.icmp(ICmpPred::Eq, f_slen, c0);
    fb.branch(f_done, bb_done, bb_final_body);

    fb.switch_to_block(bb_final_body);
    let f_slen_dec = fb.sub(f_slen, c1);
    fb.store(slen_p, f_slen_dec, 8);
    let f_off = fb.mul(f_slen_dec, c32_64);
    let f_top_p = fb.ptr_offset(cv_stack_p, f_off);
    emit_copy_32(&mut fb, f_top_p, blk_p);
    let f_blk_hi = ptr_off_const(&mut fb, blk_p, 32);
    emit_copy_32(&mut fb, cv_cur_p, f_blk_hi);
    let is_root_merge = fb.icmp(ICmpPred::Eq, f_slen_dec, c0);
    let c64_32b = fb.const_int(TypeId::I32, 64);
    let f_par = fb.const_int(TypeId::I32, 4);
    let f_par_root = fb.const_int(TypeId::I32, 12);
    let p_flags = fb.select(is_root_merge, f_par_root, f_par);
    fb.call(
        compress_fid,
        &[iv_p, blk_p, c0, c64_32b, p_flags, out64_p],
        TypeId::VOID,
        None,
        None,
    );
    emit_copy_32(&mut fb, out64_p, cv_cur_p);
    fb.jump(bb_final_loop);

    fb.switch_to_block(bb_done);
    emit_copy_32(&mut fb, cv_cur_p, out32_ptr);
    fb.ret(&[]);

    fb.add_phi_incoming(chunk_phi, bb_push_cv, chunk_next);
    fb.add_phi_incoming(b_phi, bb_blk_compress, b_next);
    fb.add_phi_incoming(z_phi, bb_zero_body, zi_next);
    fb.add_phi_incoming(c_phi, bb_copy_body, ci_next);
    fb.add_phi_incoming(tot_phi, bb_merge_body, total_half);
    fb.finish();
    fid
}

#[allow(clippy::too_many_arguments)]
fn emit_flush_fn(
    module: &mut Module,
    mod_tag: &str,
    cnt_did: DataId,
    meta_did: DataId,
    offs_did: DataId,
    env_name_did: DataId,
    mode_ab_did: DataId,
    shard_prefix_did: DataId,
    shard_prefix_len: u64,
    shard_ext_did: DataId,
    hex_digits_did: DataId,
    total_counters: u32,
    stripe_bytes: u64,
    payload_len: u64,
    getenv_fid: FuncId,
    getpid_fid: FuncId,
    malloc_fid: FuncId,
    free_fid: FuncId,
    fopen_fid: FuncId,
    fwrite_fid: FuncId,
    fclose_fid: FuncId,
    blake3_fid: FuncId,
) -> FuncId {
    let sig = Signature::new(vec![], vec![], CallingConv::C);
    let meta = make_helper_meta(module);
    let fid = module.define_function(format!("__wz_pgo_flush_{mod_tag}"), sig, Some(meta));
    let func = module.defined_func_mut(fid).unwrap();
    let mut fb = FunctionBuilder::new(func);

    let bb_entry = fb.create_block();
    let bb_check_nonempty = fb.create_block();
    let bb_strlen_hdr = fb.create_block();
    let bb_strlen_body = fb.create_block();
    let bb_path_check = fb.create_block();
    let bb_dir_alloc = fb.create_block();
    let bb_dir_cp1_hdr = fb.create_block();
    let bb_dir_cp1_body = fb.create_block();
    let bb_dir_cp2_hdr = fb.create_block();
    let bb_dir_cp2_body = fb.create_block();
    let bb_dir_pid_hdr = fb.create_block();
    let bb_dir_pid_body = fb.create_block();
    let bb_dir_ext_hdr = fb.create_block();
    let bb_dir_ext_body = fb.create_block();
    let bb_alloc_buf = fb.create_block();
    let bb_cp_tpl_hdr = fb.create_block();
    let bb_cp_tpl_body = fb.create_block();
    let bb_cnt_hdr = fb.create_block();
    let bb_shard_hdr = fb.create_block();
    let bb_shard_body = fb.create_block();
    let bb_cnt_store = fb.create_block();
    let bb_write = fb.create_block();
    let bb_do_fwrite = fb.create_block();
    let bb_cleanup = fb.create_block();
    let bb_free_dir = fb.create_block();
    let bb_ret = fb.create_block();

    // bb_entry
    fb.switch_to_block(bb_entry);
    let c0 = fb.const_int(TypeId::I64, 0);
    let c1 = fb.const_int(TypeId::I64, 1);
    let c0_i8 = fb.const_int(TypeId::I8, 0);
    let null_p = fb.const_zero(TypeId::PTR);
    let env_p = fb.addr_of_data(env_name_did);
    let out_env = fb
        .call(getenv_fid, &[env_p], TypeId::PTR, None, None)
        .unwrap();
    let env_is_null = fb.icmp(ICmpPred::Eq, out_env, null_p);
    fb.branch(env_is_null, bb_ret, bb_check_nonempty);

    // bb_check_nonempty
    fb.switch_to_block(bb_check_nonempty);
    let ch0 = fb.load(out_env, TypeId::I8, 1);
    let ch0_zero = fb.icmp(ICmpPred::Eq, ch0, c0_i8);
    fb.branch(ch0_zero, bb_ret, bb_strlen_hdr);

    // bb_strlen_hdr / body
    fb.switch_to_block(bb_strlen_hdr);
    let (plen_phi, plen) = fb.phi(TypeId::I64, &[(bb_check_nonempty, c0)]);
    let cp = fb.ptr_offset(out_env, plen);
    let ch = fb.load(cp, TypeId::I8, 1);
    let is_nul = fb.icmp(ICmpPred::Eq, ch, c0_i8);
    fb.branch(is_nul, bb_path_check, bb_strlen_body);

    fb.switch_to_block(bb_strlen_body);
    let plen_next = fb.add(plen, c1);
    fb.jump(bb_strlen_hdr);

    // bb_path_check
    fb.switch_to_block(bb_path_check);
    let last_idx = fb.sub(plen, c1);
    let last_p = fb.ptr_offset(out_env, last_idx);
    let last_ch = fb.load(last_p, TypeId::I8, 1);
    let c_slash = fb.const_int(TypeId::I8, u128::from(b'/'));
    let c_bslash = fb.const_int(TypeId::I8, u128::from(b'\\'));
    let is_s1 = fb.icmp(ICmpPred::Eq, last_ch, c_slash);
    let is_s2 = fb.icmp(ICmpPred::Eq, last_ch, c_bslash);
    let is_dir = fb.binop(Opcode::Or, InstFlags::NONE, is_s1, is_s2);
    fb.branch(is_dir, bb_dir_alloc, bb_alloc_buf);

    // bb_dir_alloc: allocate `plen + shard_prefix_len + 8 (pid hex) + 7 (".wzpgo\0")`
    fb.switch_to_block(bb_dir_alloc);
    let pid32 = fb.call(getpid_fid, &[], TypeId::I32, None, None).unwrap();
    let pid64 = fb.cast(Opcode::ZExt, pid32, TypeId::I64);
    let c_pre_len = fb.const_int(TypeId::I64, u128::from(shard_prefix_len));
    let c_pid_plus_ext = fb.const_int(TypeId::I64, 8 + 7);
    let dir_tot_0 = fb.add(plen, c_pre_len);
    let dir_tot = fb.add(dir_tot_0, c_pid_plus_ext);
    let dir_buf = fb
        .call(malloc_fid, &[dir_tot], TypeId::PTR, None, None)
        .unwrap();
    let dir_null = fb.icmp(ICmpPred::Eq, dir_buf, null_p);
    fb.branch(dir_null, bb_ret, bb_dir_cp1_hdr);

    // Copy `out_env[0..plen]`
    fb.switch_to_block(bb_dir_cp1_hdr);
    let (d1_phi, d1i) = fb.phi(TypeId::I64, &[(bb_dir_alloc, c0)]);
    let d1_done = fb.icmp(ICmpPred::Uge, d1i, plen);
    fb.branch(d1_done, bb_dir_cp2_hdr, bb_dir_cp1_body);

    fb.switch_to_block(bb_dir_cp1_body);
    let d1s = fb.ptr_offset(out_env, d1i);
    let d1d = fb.ptr_offset(dir_buf, d1i);
    let d1b = fb.load(d1s, TypeId::I8, 1);
    fb.store(d1d, d1b, 1);
    let d1_next = fb.add(d1i, c1);
    fb.jump(bb_dir_cp1_hdr);

    // Copy `shard_prefix[0..shard_prefix_len]` (`"shard_<tag>_"`)
    fb.switch_to_block(bb_dir_cp2_hdr);
    let (d2_phi, d2i) = fb.phi(TypeId::I64, &[(bb_dir_cp1_hdr, c0)]);
    let d2_done = fb.icmp(ICmpPred::Uge, d2i, c_pre_len);
    fb.branch(d2_done, bb_dir_pid_hdr, bb_dir_cp2_body);

    fb.switch_to_block(bb_dir_cp2_body);
    let pre_base = fb.addr_of_data(shard_prefix_did);
    let d2s = fb.ptr_offset(pre_base, d2i);
    let d2_off = fb.add(plen, d2i);
    let d2d = fb.ptr_offset(dir_buf, d2_off);
    let d2b = fb.load(d2s, TypeId::I8, 1);
    fb.store(d2d, d2b, 1);
    let d2_next = fb.add(d2i, c1);
    fb.jump(bb_dir_cp2_hdr);

    // Format 8 lowercase hex digits of `pid64` into `dir_buf[plen + shard_prefix_len .. +8]`
    fb.switch_to_block(bb_dir_pid_hdr);
    let (dp_phi, dpi) = fb.phi(TypeId::I64, &[(bb_dir_cp2_hdr, c0)]);
    let c8_pid = fb.const_int(TypeId::I64, 8);
    let dp_done = fb.icmp(ICmpPred::Uge, dpi, c8_pid);
    fb.branch(dp_done, bb_dir_ext_hdr, bb_dir_pid_body);

    fb.switch_to_block(bb_dir_pid_body);
    let c4_pid = fb.const_int(TypeId::I64, 4);
    let c28_pid = fb.const_int(TypeId::I64, 28);
    let c0xf = fb.const_int(TypeId::I64, 0xF);
    let dpi_x4 = fb.mul(dpi, c4_pid);
    let sh = fb.sub(c28_pid, dpi_x4);
    let shifted_pid = fb.binop(Opcode::LShr, InstFlags::NONE, pid64, sh);
    let nib = fb.binop(Opcode::And, InstFlags::NONE, shifted_pid, c0xf);
    let hex_base = fb.addr_of_data(hex_digits_did);
    let hex_p = fb.ptr_offset(hex_base, nib);
    let hex_ch = fb.load(hex_p, TypeId::I8, 1);
    let pid_dst_off = fb.add(dir_tot_0, dpi);
    let pid_dst_p = fb.ptr_offset(dir_buf, pid_dst_off);
    fb.store(pid_dst_p, hex_ch, 1);
    let dp_next = fb.add(dpi, c1);
    fb.jump(bb_dir_pid_hdr);

    // Copy `".wzpgo\0"` (7 bytes) into `dir_buf[plen + shard_prefix_len + 8 .. +7]`
    fb.switch_to_block(bb_dir_ext_hdr);
    let (de_phi, dei) = fb.phi(TypeId::I64, &[(bb_dir_pid_hdr, c0)]);
    let c7_ext = fb.const_int(TypeId::I64, 7);
    let de_done = fb.icmp(ICmpPred::Uge, dei, c7_ext);
    fb.branch(de_done, bb_alloc_buf, bb_dir_ext_body);

    fb.switch_to_block(bb_dir_ext_body);
    let ext_base = fb.addr_of_data(shard_ext_did);
    let des = fb.ptr_offset(ext_base, dei);
    let ext_base_off = fb.add(dir_tot_0, c8_pid);
    let de_off = fb.add(ext_base_off, dei);
    let ded = fb.ptr_offset(dir_buf, de_off);
    let deb = fb.load(des, TypeId::I8, 1);
    fb.store(ded, deb, 1);
    let de_next = fb.add(dei, c1);
    fb.jump(bb_dir_ext_hdr);

    // bb_alloc_buf
    fb.switch_to_block(bb_alloc_buf);
    let (_, final_path) = fb.phi(TypeId::PTR, &[(bb_path_check, out_env), (bb_dir_ext_hdr, dir_buf)]);
    let (_, owned_path) = fb.phi(TypeId::PTR, &[(bb_path_check, null_p), (bb_dir_ext_hdr, dir_buf)]);
    let c_payload_len = fb.const_int(TypeId::I64, u128::from(payload_len));
    let c_total_len = fb.const_int(TypeId::I64, u128::from(payload_len + 32));
    let buf = fb
        .call(malloc_fid, &[c_total_len], TypeId::PTR, None, None)
        .unwrap();
    let buf_null = fb.icmp(ICmpPred::Eq, buf, null_p);
    fb.branch(buf_null, bb_free_dir, bb_cp_tpl_hdr);

    // Copy template bytes into `buf`
    fb.switch_to_block(bb_cp_tpl_hdr);
    let (t_phi, ti) = fb.phi(TypeId::I64, &[(bb_alloc_buf, c0)]);
    let t_done = fb.icmp(ICmpPred::Uge, ti, c_payload_len);
    fb.branch(t_done, bb_cnt_hdr, bb_cp_tpl_body);

    fb.switch_to_block(bb_cp_tpl_body);
    let meta_base = fb.addr_of_data(meta_did);
    let ts = fb.ptr_offset(meta_base, ti);
    let td = fb.ptr_offset(buf, ti);
    let tb = fb.load(ts, TypeId::I8, 1);
    fb.store(td, tb, 1);
    let ti_next = fb.add(ti, c1);
    fb.jump(bb_cp_tpl_hdr);

    // Sum shards for each counter `0..total_counters`
    fb.switch_to_block(bb_cnt_hdr);
    let (ci_phi, ci) = fb.phi(TypeId::I64, &[(bb_cp_tpl_hdr, c0)]);
    let c_num_cnts = fb.const_int(TypeId::I64, u128::from(total_counters));
    let cnt_done = fb.icmp(ICmpPred::Uge, ci, c_num_cnts);
    fb.branch(cnt_done, bb_write, bb_shard_hdr);

    fb.switch_to_block(bb_shard_hdr);
    let (si_phi, si) = fb.phi(TypeId::I64, &[(bb_cnt_hdr, c0)]);
    let (acc_phi, acc) = fb.phi(TypeId::I64, &[(bb_cnt_hdr, c0)]);
    let c_shards = fb.const_int(TypeId::I64, PGO_SHARDS as u128);
    let sh_done = fb.icmp(ICmpPred::Uge, si, c_shards);
    fb.branch(sh_done, bb_cnt_store, bb_shard_body);

    fb.switch_to_block(bb_shard_body);
    let cnt_base = fb.addr_of_data(cnt_did);
    let c_stride = fb.const_int(TypeId::I64, u128::from(stripe_bytes));
    let c8 = fb.const_int(TypeId::I64, 8);
    let s_off = fb.mul(si, c_stride);
    let c_off = fb.mul(ci, c8);
    let tot_off = fb.add(s_off, c_off);
    let elem_p = fb.ptr_offset(cnt_base, tot_off);
    let val = fb.load(elem_p, TypeId::I64, 8);
    let acc_next = fb.add(acc, val);
    let si_next = fb.add(si, c1);
    fb.jump(bb_shard_hdr);

    // Patch `acc` into `buf + offs[ci]`
    fb.switch_to_block(bb_cnt_store);
    let offs_base = fb.addr_of_data(offs_did);
    let c4 = fb.const_int(TypeId::I64, 4);
    let off_idx = fb.mul(ci, c4);
    let off_p = fb.ptr_offset(offs_base, off_idx);
    let patch_off32 = fb.load(off_p, TypeId::I32, 4);
    let patch_off64 = fb.cast(Opcode::ZExt, patch_off32, TypeId::I64);
    let dst_p = fb.ptr_offset(buf, patch_off64);
    fb.store(dst_p, acc, 1);
    let ci_next = fb.add(ci, c1);
    fb.jump(bb_cnt_hdr);

    // bb_write
    fb.switch_to_block(bb_write);
    let ck_p = fb.ptr_offset(buf, c_payload_len);
    fb.call(blake3_fid, &[buf, c_payload_len, ck_p], TypeId::VOID, None, None);
    let mode_p = fb.addr_of_data(mode_ab_did);
    let fp = fb
        .call(fopen_fid, &[final_path, mode_p], TypeId::PTR, None, None)
        .unwrap();
    let fp_null = fb.icmp(ICmpPred::Eq, fp, null_p);
    fb.branch(fp_null, bb_cleanup, bb_do_fwrite);

    fb.switch_to_block(bb_do_fwrite);
    fb.call(
        fwrite_fid,
        &[buf, c1, c_total_len, fp],
        TypeId::I64,
        None,
        None,
    );
    fb.call(fclose_fid, &[fp], TypeId::I32, None, None);
    fb.jump(bb_cleanup);

    // bb_cleanup
    fb.switch_to_block(bb_cleanup);
    fb.call(free_fid, &[buf], TypeId::VOID, None, None);
    fb.jump(bb_free_dir);

    // bb_free_dir
    fb.switch_to_block(bb_free_dir);
    fb.call(free_fid, &[owned_path], TypeId::VOID, None, None);
    fb.jump(bb_ret);

    fb.switch_to_block(bb_ret);
    fb.ret(&[]);

    fb.add_phi_incoming(plen_phi, bb_strlen_body, plen_next);
    fb.add_phi_incoming(d1_phi, bb_dir_cp1_body, d1_next);
    fb.add_phi_incoming(d2_phi, bb_dir_cp2_body, d2_next);
    fb.add_phi_incoming(dp_phi, bb_dir_pid_body, dp_next);
    fb.add_phi_incoming(de_phi, bb_dir_ext_body, de_next);
    fb.add_phi_incoming(t_phi, bb_cp_tpl_body, ti_next);
    fb.add_phi_incoming(ci_phi, bb_cnt_store, ci_next);
    fb.add_phi_incoming(si_phi, bb_shard_body, si_next);
    fb.add_phi_incoming(acc_phi, bb_shard_body, acc_next);
    fb.finish();
    fid
}

fn emit_init_fn(
    module: &mut Module,
    mod_tag: &str,
    flush_fid: FuncId,
    atexit_fid: FuncId,
) -> FuncId {
    let sig = Signature::new(vec![], vec![], CallingConv::C);
    let meta = make_helper_meta(module);
    let fid = module.define_function(format!("__wz_pgo_init_{mod_tag}"), sig, Some(meta));
    let func = module.defined_func_mut(fid).unwrap();
    let mut fb = FunctionBuilder::new(func);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let flush_ptr = fb.addr_of_func(flush_fid);
    fb.call(atexit_fid, &[flush_ptr], TypeId::I32, None, None);
    fb.ret(&[]);
    fb.finish();
    fid
}

fn ptr_off_const(fb: &mut FunctionBuilder<'_>, base: ValueId, off: u64) -> ValueId {
    if off == 0 {
        base
    } else {
        let c = fb.const_int(TypeId::I64, u128::from(off));
        fb.ptr_offset(base, c)
    }
}

fn emit_copy_32(fb: &mut FunctionBuilder<'_>, src: ValueId, dst: ValueId) {
    for i in 0..4u64 {
        let sp = ptr_off_const(fb, src, i * 8);
        let dp = ptr_off_const(fb, dst, i * 8);
        let w = fb.load(sp, TypeId::I64, 1);
        fb.store(dp, w, 1);
    }
}
