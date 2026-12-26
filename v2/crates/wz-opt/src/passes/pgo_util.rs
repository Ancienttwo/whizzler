//! Shared PGO structural hashing, MST edge selection/reconstruction, and CFG/inlining/ICF
//! count propagation utilities (`TS-1602`).
//!
//! All helpers in this module preserve explicit `0` PGO counts (`Some(0)` entry count,
//! `(bb, 0)` block counts, `(src, dst, 0)` edge counts) so profiled-zero cold paths remain
//! distinguishable from unprofiled (`None`) code throughout the optimization pipeline.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, FuncId, Function, Module, Opcode};

use crate::analysis::CfgInfo;

/// Sentinel `u32` representing the virtual super-node (`V_SUPER`) in raw MST chord edge records.
pub const PGO_VIRTUAL_NODE: u32 = u32::MAX;

/// Absolute block execution count threshold above which a profiled block is classified as
/// `Tier::Hot` (even outside loops).
pub const PGO_HOT_BLOCK_THRESHOLD: u64 = 100;

/// Computes a deterministic structural FNV-1a 64-bit hash over RPO block degrees and
/// terminator opcodes so `Record` and `Use` pipelines match functions reliably.
pub fn compute_pgo_cfg_hash(func: &Function) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    #[inline]
    fn mix(h: &mut u64, v: u64) {
        for b in v.to_le_bytes() {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(FNV_PRIME);
        }
    }

    let cfg = CfgInfo::compute(func);
    let rpo = cfg.rpo();
    let mut rpo_idx = vec![u32::MAX; func.blocks.len()];
    for (idx, &bb) in rpo.iter().enumerate() {
        rpo_idx[bb.index()] = idx as u32;
    }

    let mut h = FNV_OFFSET;
    mix(&mut h, rpo.len() as u64);

    for &bb in rpo {
        let preds = cfg.preds(bb);
        let succs = cfg.succs(bb);
        mix(&mut h, preds.len() as u64);
        mix(&mut h, succs.len() as u64);

        let last = func.blocks[bb.index()].last_inst;
        if last.is_valid() && last.index() < func.insts.len() {
            let term = func.insts[last.index()];
            mix(&mut h, term.op as u64);
            if term.op == Opcode::Switch
                && let Some(sw) = func.aux_switches.get(term.aux as usize)
            {
                mix(&mut h, sw.cases.len() as u64);
            }
            func.for_each_terminator_succ(&term, |succ| {
                let s_idx = if succ.is_valid() && succ.index() < rpo_idx.len() {
                    rpo_idx[succ.index()]
                } else {
                    u32::MAX
                };
                mix(&mut h, u64::from(s_idx));
            });
        } else {
            mix(&mut h, 0xFFFF);
        }
    }

    // Ensure hash is non-zero for non-empty functions so `pgo_cfg_hash == 0` stays sentinel for none.
    if h == 0 { 1 } else { h }
}

/// Directed edge in the augmented CFG (`PGO_VIRTUAL_NODE` = super entry/exit node).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct MstEdge {
    pub src: u32,
    pub dst: u32,
}

/// Result of deterministic MST edge selection for a function CFG.
#[derive(Clone, Debug)]
pub struct MstPlan {
    /// All augmented CFG edges in deterministic order.
    pub all_edges: Vec<MstEdge>,
    /// Indices into `all_edges` forming the spanning tree `T`.
    pub tree_edges: Vec<usize>,
    /// Indices into `all_edges` forming the instrumented chord set `C = E \ T`.
    pub chord_edges: Vec<usize>,
    /// Reachable blocks in RPO order.
    pub rpo_blocks: Vec<BlockId>,
}

/// Computes a deterministic spanning tree `T` and chord set `C = E \ T` over the augmented CFG.
///
/// Priority ordering for tree inclusion puts `(V_SUPER, bb0)` and non-loop exit/fallthrough
/// edges into `T` first, while pushing self-loops, backedges, and branch arms into `C` so
/// hot loops require minimal instrumentation and zero critical splits when avoidable.
pub fn compute_mst_plan(func: &Function) -> MstPlan {
    let cfg = CfgInfo::compute(func);
    let rpo = cfg.rpo().to_vec();
    if rpo.is_empty() {
        return MstPlan {
            all_edges: Vec::new(),
            tree_edges: Vec::new(),
            chord_edges: Vec::new(),
            rpo_blocks: Vec::new(),
        };
    }

    let n = func.blocks.len();
    let mut rpo_pos = vec![u32::MAX; n];
    for (idx, &bb) in rpo.iter().enumerate() {
        rpo_pos[bb.index()] = idx as u32;
    }

    // Collect all unique augmented edges:
    // 1. Virtual entry edge (V_SUPER -> bb0)
    // 2. Real reachable CFG edges (u -> v) in RPO / succ order
    // 3. Virtual exit edges (b -> V_SUPER) for every reachable block with 0 real successors
    let mut all_edges: Vec<MstEdge> = Vec::new();
    let mut seen: FxHashSet<MstEdge> = FxHashSet::default();
    let mut push_edge = |src: u32, dst: u32| {
        let e = MstEdge { src, dst };
        if seen.insert(e) {
            all_edges.push(e);
        }
    };

    push_edge(PGO_VIRTUAL_NODE, rpo[0].raw());
    for &u in &rpo {
        let succs = cfg.succs(u);
        if succs.is_empty() {
            push_edge(u.raw(), PGO_VIRTUAL_NODE);
        } else {
            for &v in succs {
                if v.is_valid() && v.index() < n && rpo_pos[v.index()] != u32::MAX {
                    push_edge(u.raw(), v.raw());
                }
            }
        }
    }

    // Assign deterministic Kruskal priority (smaller priority = preferred in spanning tree T):
    // 0: virtual entry (V_SUPER -> bb0)
    // 1: virtual exits (b -> V_SUPER)
    // 2: EH-pad target edges (e.g. Invoke unwind / CatchSwitch handlers — hardest to split!)
    // 3: critical Invoke edges (`Invoke` normal edge with `preds(v).len() > 1`)
    // 4: critical forward edges (`Branch`/`Switch` with `preds(v).len() > 1`)
    // 5: single-succ forward edges (u -> v where succs(u).len() == 1 and not backedge)
    // 6: non-critical forward edges (`preds(v).len() == 1`, cheap to instrument inside `v`)
    // 7: backedges (rpo_pos[dst] <= rpo_pos[src]) — prefer instrumenting outside T
    let mut edge_order: Vec<usize> = (0..all_edges.len()).collect();
    edge_order.sort_by_key(|&idx| {
        let e = all_edges[idx];
        let prio: u8 = if e.src == PGO_VIRTUAL_NODE {
            0
        } else if e.dst == PGO_VIRTUAL_NODE {
            1
        } else {
            let u = BlockId::new(e.src);
            let v = BlockId::new(e.dst);
            let v_first = func.blocks[v.index()].first_inst;
            let v_starts_eh = v_first.is_valid()
                && func
                    .insts
                    .get(v_first.index())
                    .is_some_and(|i| i.op.is_eh_pad() || i.op == Opcode::CatchSwitch);
            let u_last = func.blocks[u.index()].last_inst;
            let u_is_invoke = u_last.is_valid()
                && func
                    .insts
                    .get(u_last.index())
                    .is_some_and(|i| i.op == Opcode::Invoke);
            let is_back = rpo_pos[v.index()] <= rpo_pos[u.index()];
            if v_starts_eh {
                2
            } else if u_is_invoke && cfg.preds(v).len() > 1 {
                3
            } else if is_back {
                7
            } else if cfg.succs(u).len() == 1 {
                5
            } else if cfg.preds(v).len() == 1 {
                6
            } else {
                4
            }
        };
        (prio, idx)
    });

    // Disjoint-set union over nodes `0..n` + super-node `n`.
    let super_node = n;
    let mut parent: Vec<usize> = (0..=n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let node_id = |raw: u32| -> usize {
        if raw == PGO_VIRTUAL_NODE {
            super_node
        } else {
            raw as usize
        }
    };

    let mut in_tree = vec![false; all_edges.len()];
    for &idx in &edge_order {
        let e = all_edges[idx];
        let ru = find(&mut parent, node_id(e.src));
        let rv = find(&mut parent, node_id(e.dst));
        if ru != rv {
            parent[ru] = rv;
            in_tree[idx] = true;
        }
    }

    let mut tree_edges = Vec::new();
    let mut chord_edges = Vec::new();
    for (idx, &is_t) in in_tree.iter().enumerate() {
        if is_t {
            tree_edges.push(idx);
        } else {
            chord_edges.push(idx);
        }
    }

    MstPlan {
        all_edges,
        tree_edges,
        chord_edges,
        rpo_blocks: rpo,
    }
}

/// Reconstructed `(entry_count, block_counts, edge_counts)` returned by [`reconstruct_from_mst_chords`].
pub type ReconstructedPgoCounts = (u64, Vec<(BlockId, u64)>, Vec<(BlockId, BlockId, u64)>);

/// Reconstructs exact `(entry_count, block_counts, edge_counts)` for `func` from a map of
/// observed MST chord edge counts using Kirchhoff flow conservation on the spanning tree `T`.
pub fn reconstruct_from_mst_chords(
    func: &Function,
    chord_counts: &[(u32, u32, u64)],
) -> ReconstructedPgoCounts {
    let plan = compute_mst_plan(func);
    if plan.rpo_blocks.is_empty() {
        return (0, Vec::new(), Vec::new());
    }

    let n = func.blocks.len();
    let super_node = n;
    let node_id = |raw: u32| -> usize {
        if raw == PGO_VIRTUAL_NODE {
            super_node
        } else {
            raw as usize
        }
    };

    let mut chord_map: FxHashMap<(u32, u32), u64> = FxHashMap::default();
    for &(s, d, c) in chord_counts {
        *chord_map.entry((s, d)).or_insert(0) = chord_map.get(&(s, d)).copied().unwrap_or(0).saturating_add(c);
    }

    let mut edge_vals: Vec<Option<i128>> = vec![None; plan.all_edges.len()];
    for &cidx in &plan.chord_edges {
        let e = plan.all_edges[cidx];
        let v = chord_map.get(&(e.src, e.dst)).copied().unwrap_or(0);
        edge_vals[cidx] = Some(i128::from(v));
    }

    // Build tree adjacency list and root `T` at `super_node` (`V_SUPER`).
    let mut tree_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n + 1];
    for &tidx in &plan.tree_edges {
        let e = plan.all_edges[tidx];
        let u = node_id(e.src);
        let v = node_id(e.dst);
        tree_adj[u].push((v, tidx));
        tree_adj[v].push((u, tidx));
    }

    // Build incident edge lists for every real vertex.
    let mut inc_in: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    let mut inc_out: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for (idx, e) in plan.all_edges.iter().enumerate() {
        inc_out[node_id(e.src)].push(idx);
        inc_in[node_id(e.dst)].push(idx);
    }

    // Iterative DFS from `super_node` to obtain post-order (leaves first, root last).
    let mut parent_edge: Vec<Option<usize>> = vec![None; n + 1];
    let mut visited = vec![false; n + 1];
    let mut post_order: Vec<usize> = Vec::with_capacity(n + 1);
    let mut stack: Vec<(usize, bool)> = vec![(super_node, false)];
    while let Some((u, expanded)) = stack.pop() {
        if expanded {
            post_order.push(u);
            continue;
        }
        if visited[u] {
            continue;
        }
        visited[u] = true;
        stack.push((u, true));
        for &(v, tidx) in &tree_adj[u] {
            if !visited[v] {
                parent_edge[v] = Some(tidx);
                stack.push((v, false));
            }
        }
    }

    // Solve each tree edge bottom-up via flow conservation: sum(in) == sum(out).
    for &u in &post_order {
        if u == super_node {
            continue;
        }
        let Some(pe) = parent_edge[u] else {
            continue;
        };
        if edge_vals[pe].is_some() {
            continue;
        }
        let mut known_in: i128 = 0;
        let mut known_out: i128 = 0;
        for &eidx in &inc_in[u] {
            if eidx != pe
                && let Some(v) = edge_vals[eidx]
            {
                known_in += v;
            }
        }
        for &eidx in &inc_out[u] {
            if eidx != pe
                && let Some(v) = edge_vals[eidx]
            {
                known_out += v;
            }
        }
        let e = plan.all_edges[pe];
        let solved = if node_id(e.dst) == u {
            // `pe` is an incoming edge to `u`: val + known_in = known_out => val = known_out - known_in
            (known_out - known_in).max(0)
        } else {
            // `pe` is an outgoing edge from `u`: known_in = known_out + val => val = known_in - known_out
            (known_in - known_out).max(0)
        };
        edge_vals[pe] = Some(solved);
    }

    // Extract entry count, per-block counts, and real edge counts (explicitly retaining 0s!).
    let mut entry_count = 0u64;
    let mut edge_counts: Vec<(BlockId, BlockId, u64)> = Vec::new();
    for (idx, e) in plan.all_edges.iter().enumerate() {
        let count = edge_vals[idx].unwrap_or(0).clamp(0, i128::from(u64::MAX)) as u64;
        if e.src == PGO_VIRTUAL_NODE && e.dst == plan.rpo_blocks[0].raw() {
            entry_count = count;
        } else if e.src != PGO_VIRTUAL_NODE && e.dst != PGO_VIRTUAL_NODE {
            edge_counts.push((BlockId::new(e.src), BlockId::new(e.dst), count));
        }
    }
    edge_counts.sort_unstable_by_key(|&(s, d, _)| (s, d));

    let mut block_counts: Vec<(BlockId, u64)> = Vec::with_capacity(func.blocks.len());
    let mut reachable = vec![false; n];
    for &bb in &plan.rpo_blocks {
        reachable[bb.index()] = true;
    }
    for bi in 0..n {
        let bb = BlockId::from_usize(bi);
        if !reachable[bi] {
            block_counts.push((bb, 0));
            continue;
        }
        let mut sum_in = 0u64;
        for &eidx in &inc_in[bi] {
            let v = edge_vals[eidx].unwrap_or(0).clamp(0, i128::from(u64::MAX)) as u64;
            sum_in = sum_in.saturating_add(v);
        }
        let mut sum_out = 0u64;
        for &eidx in &inc_out[bi] {
            let v = edge_vals[eidx].unwrap_or(0).clamp(0, i128::from(u64::MAX)) as u64;
            sum_out = sum_out.saturating_add(v);
        }
        block_counts.push((bb, sum_in.max(sum_out)));
    }
    block_counts.sort_unstable_by_key(|&(bb, _)| bb);

    (entry_count, block_counts, edge_counts)
}

/// Derives `branch_weights` fallback entries from `func.pgo_edge_counts` for all `Branch`
/// terminators whose outgoing edge counts have a non-zero total.
pub fn derive_branch_weights_from_pgo(func: &mut Function) {
    if func.pgo_edge_counts.is_empty() {
        return;
    }
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() || last.index() >= func.insts.len() {
            continue;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 {
            continue;
        }
        let t_bb = BlockId::new(ops[1]);
        let f_bb = BlockId::new(ops[2]);
        if t_bb == f_bb {
            continue;
        }
        let Some(tc) = func.pgo_edge_count(bb, t_bb) else {
            continue;
        };
        let Some(fc) = func.pgo_edge_count(bb, f_bb) else {
            continue;
        };
        if tc == 0 && fc == 0 {
            continue;
        }
        let (tw, fw) = scale_pair_to_u32(tc, fc);
        func.set_branch_weight(bb, tw, fw);
    }
}

/// Scales `(a, b)` down into non-overflowing `u32` weights preserving ratio (with at least 1
/// on the larger side and preserving exact 0 on a zero side).
fn scale_pair_to_u32(a: u64, b: u64) -> (u32, u32) {
    let max_v = a.max(b);
    if max_v <= u64::from(u32::MAX / 2) {
        return (a as u32, b as u32);
    }
    let shift = 64 - max_v.leading_zeros() - 30;
    let sa = (a >> shift) as u32;
    let sb = (b >> shift) as u32;
    (
        if a > 0 { sa.max(1) } else { 0 },
        if b > 0 { sb.max(1) } else { 0 },
    )
}

// ---------------------------------------------------------------------------
// Exact CFG Transformation & Inlining/Splitting/ICF Count Propagation
// ---------------------------------------------------------------------------

/// Exact edge-split PGO propagation: inserting `new_bb` along edge `(pred -> succ)`.
///
/// Sets `new_bb`'s block count to `edge_count(pred, succ)` (NOT `block_count(pred)`!),
/// removes `(pred, succ)` and inserts `(pred, new_bb)` and `(new_bb, succ)` with that
/// exact same edge count — strictly preserving `0` counts.
pub fn propagate_pgo_on_edge_split(
    func: &mut Function,
    pred: BlockId,
    succ: BlockId,
    new_bb: BlockId,
) {
    if !func.has_pgo_profile() {
        return;
    }
    let edge_cnt = match func.pgo_edge_count(pred, succ) {
        Some(c) => c,
        None => return,
    };
    func.pgo_edge_counts
        .retain(|&(s, d, _)| !(s == pred && d == succ));
    func.set_pgo_block_count(new_bb, edge_cnt);
    func.set_pgo_edge_count(pred, new_bb, edge_cnt);
    func.set_pgo_edge_count(new_bb, succ, edge_cnt);
}

/// Remaps `pgo_block_counts`, `pgo_edge_counts`, and `locs` across block compaction (`compact_blocks`).
/// Drops ONLY deleted blocks (`!keep[bb]`) and explicitly retains all `0` counts!
pub fn remap_pgo_on_compact_blocks(func: &mut Function, keep: &[bool], remap: &[BlockId]) {
    let old_n = keep.len();
    if !func.locs.is_empty() {
        let mut new_locs: Vec<(BlockId, u32)> = Vec::with_capacity(func.locs.len());
        for &(bb, line) in &func.locs {
            if bb.is_valid() && bb.index() < old_n && keep[bb.index()] {
                let nbb = remap[bb.index()];
                if nbb.is_valid() {
                    new_locs.push((nbb, line));
                }
            }
        }
        new_locs.sort_unstable_by_key(|&(bb, _)| bb);
        new_locs.dedup_by_key(|e| e.0);
        func.locs = new_locs;
    }
    if !func.has_pgo_profile() {
        return;
    }

    let mut new_blocks: Vec<(BlockId, u64)> = Vec::with_capacity(func.pgo_block_counts.len());
    for &(bb, count) in &func.pgo_block_counts {
        if bb.is_valid() && bb.index() < old_n && keep[bb.index()] {
            let nbb = remap[bb.index()];
            if nbb.is_valid() {
                new_blocks.push((nbb, count));
            }
        }
    }
    new_blocks.sort_unstable_by_key(|&(bb, _)| bb);
    new_blocks.dedup_by(|b, a| {
        if a.0 == b.0 {
            a.1 = a.1.saturating_add(b.1);
            true
        } else {
            false
        }
    });
    func.pgo_block_counts = new_blocks;

    let mut new_edges: Vec<(BlockId, BlockId, u64)> =
        Vec::with_capacity(func.pgo_edge_counts.len());
    for &(src, dst, count) in &func.pgo_edge_counts {
        if src.is_valid()
            && src.index() < old_n
            && keep[src.index()]
            && dst.is_valid()
            && dst.index() < old_n
            && keep[dst.index()]
        {
            let ns = remap[src.index()];
            let nd = remap[dst.index()];
            if ns.is_valid() && nd.is_valid() {
                new_edges.push((ns, nd, count));
            }
        }
    }
    new_edges.sort_unstable_by_key(|&(s, d, _)| (s, d));
    new_edges.dedup_by(|b, a| {
        if a.0 == b.0 && a.1 == b.1 {
            a.2 = a.2.saturating_add(b.2);
            true
        } else {
            false
        }
    });
    func.pgo_edge_counts = new_edges;
}

/// Scrubs only out-of-bounds or non-existent CFG edges from PGO metadata and `locs` while
/// strictly retaining explicit `0` counts on live blocks and live edges.
pub fn scrub_stale_pgo_counts(func: &mut Function) {
    let num_blocks = func.blocks.len();
    if !func.locs.is_empty() {
        func.locs
            .retain(|&(bb, _)| bb.is_valid() && bb.index() < num_blocks);
        func.locs.sort_unstable_by_key(|&(bb, _)| bb);
        func.locs.dedup_by_key(|e| e.0);
    }
    if !func.has_pgo_profile() {
        return;
    }
    func.pgo_block_counts
        .retain(|&(bb, _)| bb.is_valid() && bb.index() < num_blocks);
    func.pgo_block_counts.sort_unstable_by_key(|&(bb, _)| bb);
    func.pgo_block_counts.dedup_by_key(|entry| entry.0);

    // Keep edges whose endpoints are in-bounds and where `dst` is an actual terminator succ of `src`.
    let mut valid_edges: FxHashSet<(BlockId, BlockId)> = FxHashSet::default();
    for bi in 0..num_blocks {
        let src = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_valid() && last.index() < func.insts.len() {
            let term = func.insts[last.index()];
            func.for_each_terminator_succ(&term, |dst| {
                if dst.is_valid() && dst.index() < num_blocks {
                    valid_edges.insert((src, dst));
                }
            });
        }
    }
    func.pgo_edge_counts
        .retain(|&(src, dst, _)| valid_edges.contains(&(src, dst)));
    func.pgo_edge_counts
        .sort_unstable_by_key(|&(s, d, _)| (s, d));
    func.pgo_edge_counts
        .dedup_by_key(|entry| (entry.0, entry.1));
}

/// Propagates PGO counts when splicing single-predecessor block `b` onto the end of `a`
/// (`a -> b -> b_succs` becomes `a -> b_succs`). Retains explicit `0` counts.
pub fn propagate_pgo_on_splice(func: &mut Function, a: BlockId, b: BlockId, b_succs: &[BlockId]) {
    if !func.has_pgo_profile() {
        return;
    }
    // Remove internal edge `(a, b)` and transfer all `(b, s)` outgoing edges to `(a, s)`.
    func.pgo_edge_counts
        .retain(|&(s, d, _)| !(s == a && d == b));
    let mut moved: Vec<(BlockId, u64)> = Vec::new();
    for &succ in b_succs {
        if let Some(cnt) = func.pgo_edge_count(b, succ) {
            moved.push((succ, cnt));
        }
    }
    func.pgo_edge_counts.retain(|&(s, _, _)| s != b);
    for (succ, cnt) in moved {
        let new_cnt = func
            .pgo_edge_count(a, succ)
            .map_or(cnt, |prev| prev.saturating_add(cnt));
        func.set_pgo_edge_count(a, succ, new_cnt);
    }
    func.pgo_block_counts.retain(|&(bb, _)| bb != b);
}

/// Propagates PGO counts when collapsing an empty self-loop latch (`hdr -> latch -> hdr`
/// becomes `hdr -> hdr`). Retains explicit `0` counts.
pub fn propagate_pgo_on_collapse_latch(func: &mut Function, hdr: BlockId, latch: BlockId) {
    if !func.has_pgo_profile() {
        return;
    }
    let latch_cnt = func
        .pgo_edge_count(hdr, latch)
        .or_else(|| func.pgo_edge_count(latch, hdr))
        .or_else(|| func.pgo_block_count(latch));
    func.pgo_edge_counts
        .retain(|&(s, d, _)| s != latch && d != latch);
    func.pgo_block_counts.retain(|&(bb, _)| bb != latch);
    if let Some(cnt) = latch_cnt {
        let cur = func
            .pgo_edge_count(hdr, hdr)
            .map_or(cnt, |prev| prev.saturating_add(cnt));
        func.set_pgo_edge_count(hdr, hdr, cur);
    }
}

/// Propagates PGO counts when folding identical diamond arms (`a -> {t_bb, f_bb}` into `a`).
pub fn propagate_pgo_on_fold_diamond(func: &mut Function, a: BlockId, t_bb: BlockId, f_bb: BlockId) {
    if !func.has_pgo_profile() {
        return;
    }
    func.pgo_edge_counts
        .retain(|&(s, d, _)| !(s == a && (d == t_bb || d == f_bb)) && s != t_bb && s != f_bb);
    func.pgo_block_counts
        .retain(|&(bb, _)| bb != t_bb && bb != f_bb);
}

/// Propagates PGO counts when jump-threading `pred -> m -> target` directly to `pred -> target`.
///
/// Subtracts the threaded edge share `flow = edge_count(pred, m)` from `m`'s block count
/// and `(m, target)` edge count (clamping at `0` while strictly retaining `0` entries!),
/// removes `(pred, m)`, and adds `flow` to `(pred, target)`.
pub fn propagate_pgo_on_thread_edge(
    func: &mut Function,
    pred: BlockId,
    m: BlockId,
    target: BlockId,
) {
    if !func.has_pgo_profile() {
        return;
    }
    let Some(flow) = func.pgo_edge_count(pred, m) else {
        return;
    };
    func.pgo_edge_counts
        .retain(|&(s, d, _)| !(s == pred && d == m));

    let pred_tgt = func
        .pgo_edge_count(pred, target)
        .map_or(flow, |prev| prev.saturating_add(flow));
    func.set_pgo_edge_count(pred, target, pred_tgt);

    if let Some(m_cnt) = func.pgo_block_count(m) {
        func.set_pgo_block_count(m, m_cnt.saturating_sub(flow));
    }
    if let Some(mt_cnt) = func.pgo_edge_count(m, target) {
        func.set_pgo_edge_count(m, target, mt_cnt.saturating_sub(flow));
    }
}

/// Returns `true` if a branch at `bb` is strongly skewed according to `pgo_edge_counts`
/// (`min(t, f) * 20 < t + f`, i.e., `< 5%` taken on the cold side).
pub fn is_pgo_skewed_branch(func: &Function, bb: BlockId, t_bb: BlockId, f_bb: BlockId) -> bool {
    if let (Some(tc), Some(fc)) = (func.pgo_edge_count(bb, t_bb), func.pgo_edge_count(bb, f_bb)) {
        let tot = tc.saturating_add(fc);
        return tot > 0 && tc.min(fc).saturating_mul(20) < tot;
    }
    false
}

/// Scales a count `c` by `num / den` using `u128` arithmetic to avoid overflow;
/// preserves exact `0` when `c == 0` or `num == 0`.
#[inline]
pub fn scale_count(c: u64, num: u64, den: u64) -> u64 {
    if c == 0 || num == 0 {
        return 0;
    }
    if den == 0 {
        return num;
    }
    let scaled = (u128::from(c) * u128::from(num)) / u128::from(den);
    scaled.min(u128::from(u64::MAX)) as u64
}

/// Propagates and scales PGO counts when inlining `callee` into `caller` at `call_bb`
/// (whose tail was split into `cont_bb`, with cloned callee blocks mapped via `block_map`
/// and `tail_block_map`). Preserves explicit `0` counts everywhere.
#[allow(clippy::too_many_arguments)]
pub fn scale_pgo_on_inline(
    caller: &mut Function,
    callee: &Function,
    call_bb: BlockId,
    cont_bb: BlockId,
    call_site_count: Option<u64>,
    block_map: &[BlockId],
    tail_block_map: &[BlockId],
    callee_return_blocks: &[BlockId],
) {
    if !caller.has_pgo_profile() && !callee.has_pgo_profile() {
        return;
    }
    let site_cnt = call_site_count
        .or_else(|| caller.pgo_block_count(call_bb))
        .or(caller.pgo_entry_count);

    // Move caller's outgoing edges from `call_bb` to `cont_bb`, and set `cont_bb` count.
    if let Some(sc) = site_cnt {
        caller.set_pgo_block_count(cont_bb, sc);
    }
    let old_outs: Vec<(BlockId, u64)> = caller
        .pgo_edge_counts
        .iter()
        .filter(|&&(s, _, _)| s == call_bb)
        .map(|&(_, d, c)| (d, c))
        .collect();
    caller.pgo_edge_counts.retain(|&(s, _, _)| s != call_bb);
    for (dst, cnt) in old_outs {
        caller.set_pgo_edge_count(cont_bb, dst, cnt);
    }

    if let Some(&callee_entry_mapped) = block_map.first()
        && let Some(sc) = site_cnt
    {
        caller.set_pgo_edge_count(call_bb, callee_entry_mapped, sc);
    }

    // Scale callee block & edge counts by `site_cnt / callee_entry_count`.
    if let Some(sc) = site_cnt {
        let callee_entry = callee
            .pgo_entry_count
            .or_else(|| callee.pgo_block_count(BlockId::new(0)))
            .unwrap_or(0);

        if callee.has_pgo_profile() {
            for &(cbb, cnt) in &callee.pgo_block_counts {
                if let Some(&mapped) = block_map.get(cbb.index()) {
                    let scaled = if callee_entry == 0 {
                        if cnt == 0 { 0 } else { sc }
                    } else {
                        scale_count(cnt, sc, callee_entry)
                    };
                    caller.set_pgo_block_count(mapped, scaled);
                }
            }
            for &(src, dst, cnt) in &callee.pgo_edge_counts {
                if let (Some(&ms), Some(&md)) = (
                    tail_block_map.get(src.index()),
                    block_map.get(dst.index()),
                ) {
                    let scaled = if callee_entry == 0 {
                        if cnt == 0 { 0 } else { sc }
                    } else {
                        scale_count(cnt, sc, callee_entry)
                    };
                    caller.set_pgo_edge_count(ms, md, scaled);
                }
            }
        } else {
            // Unprofiled callee inlined into profiled caller: propagate `site_cnt` to cloned blocks.
            for &mapped in block_map {
                caller.set_pgo_block_count(mapped, sc);
            }
        }

        // Connect callee return blocks -> `cont_bb`.
        for &ret_mapped in callee_return_blocks {
            let ret_cnt = caller.pgo_block_count(ret_mapped).unwrap_or(sc);
            caller.set_pgo_edge_count(ret_mapped, cont_bb, ret_cnt);
        }
    }
}

/// Splits PGO profile metadata when `HotFastPathSplitPass` outlines `region_blocks` into
/// `helper` (with `block_map: old_bb -> helper_bb`, helper entry `helper_bb0`) and replaces
/// the region in `caller` with `trampoline_bb`.
#[allow(clippy::too_many_arguments)]
pub fn split_pgo_on_hot_outline(
    caller: &mut Function,
    helper: &mut Function,
    outside_preds: &[BlockId],
    region_entry: BlockId,
    region_blocks: &[BlockId],
    block_map: &FxHashMap<BlockId, BlockId>,
    helper_bb0: BlockId,
    trampoline_bb: BlockId,
    merge_bb: Option<BlockId>,
) {
    if !caller.has_pgo_profile() {
        return;
    }
    let in_region: FxHashSet<BlockId> = region_blocks.iter().copied().collect();

    // Compute total entry count flowing from `outside_preds` into `region_entry`.
    let mut entry_flow: Option<u64> = None;
    for &pred in outside_preds {
        if let Some(ec) = caller.pgo_edge_count(pred, region_entry) {
            entry_flow = Some(entry_flow.unwrap_or(0).saturating_add(ec));
        }
    }
    let region_entry_cnt = entry_flow.or_else(|| caller.pgo_block_count(region_entry));

    // Populate `helper` PGO metadata cleanly.
    helper.pgo_entry_count = region_entry_cnt;
    if let Some(ec) = region_entry_cnt {
        helper.set_pgo_block_count(helper_bb0, ec);
        if let Some(&mapped_entry) = block_map.get(&region_entry) {
            helper.set_pgo_edge_count(helper_bb0, mapped_entry, ec);
        }
    }
    for &old_bb in region_blocks {
        if let (Some(&new_bb), Some(cnt)) = (block_map.get(&old_bb), caller.pgo_block_count(old_bb))
        {
            helper.set_pgo_block_count(new_bb, cnt);
        }
    }
    for &(src, dst, cnt) in &caller.pgo_edge_counts {
        if in_region.contains(&src)
            && in_region.contains(&dst)
            && let (Some(&ns), Some(&nd)) = (block_map.get(&src), block_map.get(&dst))
        {
            helper.set_pgo_edge_count(ns, nd, cnt);
        }
    }

    // Update `caller`: redirect `(pred -> region_entry)` to `(pred -> trampoline_bb)`,
    // set `trampoline_bb` count, connect `(trampoline_bb -> merge_bb)` if SingleExit.
    if let Some(ec) = region_entry_cnt {
        caller.set_pgo_block_count(trampoline_bb, ec);
        if let Some(m) = merge_bb {
            caller.set_pgo_edge_count(trampoline_bb, m, ec);
        }
    }
    for &pred in outside_preds {
        if let Some(ec) = caller.pgo_edge_count(pred, region_entry) {
            caller.set_pgo_edge_count(pred, trampoline_bb, ec);
        }
    }
}

/// Sums PGO counts across folded ICF equivalence classes (`remove_map` + `thunk_map`) into
/// each canonical representative using RPO block alignment and `saturating_add`, preserving
/// `Some(0)` when all folded copies were `Some(0)` and updating `canon_fn.meta.cold`.
pub fn sum_pgo_on_icf_fold(
    module: &mut Module,
    remove_map: &FxHashMap<FuncId, FuncId>,
    thunk_map: &FxHashMap<FuncId, FuncId>,
) {
    let mut folds_by_canon: FxHashMap<FuncId, Vec<FuncId>> = FxHashMap::default();
    for (&dup_id, &canon_id) in remove_map.iter().chain(thunk_map.iter()) {
        folds_by_canon.entry(canon_id).or_default().push(dup_id);
    }

    let mut canons: Vec<FuncId> = folds_by_canon.keys().copied().collect();
    canons.sort_unstable();

    for canon_id in canons {
        let mut dups = folds_by_canon.remove(&canon_id).unwrap();
        dups.sort_unstable();

        // Snapshot canon RPO and every dup's RPO + PGO counts before mutating `canon_fn`.
        let Some(canon_rpo) = module
            .defined_func(canon_id)
            .map(|f| CfgInfo::compute(f).rpo().to_vec())
        else {
            continue;
        };

        struct DupPgo {
            entry: Option<u64>,
            blocks: Vec<(BlockId, u64)>,
            edges: Vec<(BlockId, BlockId, u64)>,
        }
        let mut snapshots: Vec<DupPgo> = Vec::new();
        for dup_id in dups {
            let Some(dup_fn) = module.defined_func(dup_id) else {
                continue;
            };
            if !dup_fn.has_pgo_profile() {
                continue;
            }
            let dup_rpo = CfgInfo::compute(dup_fn).rpo().to_vec();
            if dup_rpo.len() != canon_rpo.len() {
                // Still sum entry count if block alignment differs unexpectedly.
                snapshots.push(DupPgo {
                    entry: dup_fn.pgo_entry_count,
                    blocks: Vec::new(),
                    edges: Vec::new(),
                });
                continue;
            }
            let mut dup_to_canon: FxHashMap<BlockId, BlockId> = FxHashMap::default();
            for (&dbb, &cbb) in dup_rpo.iter().zip(canon_rpo.iter()) {
                dup_to_canon.insert(dbb, cbb);
            }
            let blocks = dup_fn
                .pgo_block_counts
                .iter()
                .filter_map(|&(dbb, c)| dup_to_canon.get(&dbb).map(|&cbb| (cbb, c)))
                .collect();
            let edges = dup_fn
                .pgo_edge_counts
                .iter()
                .filter_map(|&(s, d, c)| {
                    Some((*dup_to_canon.get(&s)?, *dup_to_canon.get(&d)?, c))
                })
                .collect();
            snapshots.push(DupPgo {
                entry: dup_fn.pgo_entry_count,
                blocks,
                edges,
            });
        }

        if snapshots.is_empty() {
            continue;
        }
        let Some(canon_fn) = module.defined_func_mut(canon_id) else {
            continue;
        };
        for snap in snapshots {
            canon_fn.pgo_entry_count = match (canon_fn.pgo_entry_count, snap.entry) {
                (Some(a), Some(b)) => Some(a.saturating_add(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            for (cbb, cnt) in snap.blocks {
                let merged = canon_fn
                    .pgo_block_count(cbb)
                    .map_or(cnt, |prev| prev.saturating_add(cnt));
                canon_fn.set_pgo_block_count(cbb, merged);
            }
            for (cs, cd, cnt) in snap.edges {
                let merged = canon_fn
                    .pgo_edge_count(cs, cd)
                    .map_or(cnt, |prev| prev.saturating_add(cnt));
                canon_fn.set_pgo_edge_count(cs, cd, merged);
            }
        }
        if let Some(entry) = canon_fn.pgo_entry_count
            && entry > 0
        {
            canon_fn.meta.cold = false;
        }
    }
}
