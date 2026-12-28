#[allow(unused_imports)]
use std::collections::{HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};

#[allow(unused_imports)]
use rustc_hash::{FxHashMap, FxHashSet};
#[allow(unused_imports)]
use wz_ir::{
    AbiExt, AsmOperandKind, BlockId, CallTarget, ConstData, DataId, DataObject, DataReloc,
    DataSection, EhAux, EhClause, ExternFunc, FuncAlias, FuncEntry, FuncId, Function,
    FunctionMeta, GlobalRef, InstFlags, Linkage, Module, Opcode, ParamKind, RegionKind, Signature,
    TypeId, ValueId, Visibility,
};
#[allow(unused_imports)]
use wz_target::{CallingConv, CpuFeatures, OptLevel};

#[allow(unused_imports)]
use crate::pre_lto::{ModuleSymbolSummary, WzModuleMeta};
#[allow(unused_imports)]
use super::*;

#[inline]
pub(super) fn fn_inst_weight(inst_count: usize) -> usize {
    // Include per-function pass/codegen overhead (~48 inst-equivalents) plus bounded
    // superlinear scaling (at most ~2x linear for very large functions) so a single
    // giant function does not outweigh thousands of small functions during LTO packing.
    let n = inst_count.max(1);
    let capped = n.min(4096);
    n.saturating_add(48)
        .saturating_add(capped.saturating_mul(n) / 4096)
}

pub(crate) fn module_inst_weight(ir: &Module) -> usize {
    ir.functions
        .iter()
        .map(|f| fn_inst_weight(f.insts.len()))
        .sum::<usize>()
        .max(1)
}

/// Splits any module exceeding `max_funcs` or `max_insts` into balanced self-contained
/// chunks so single-CGU crates (`codegen-units=1` from `lto = true`, e.g. `just` / `bat`)
/// fan out evenly across all CPU cores in parallel partitioned ThinLTO.
///
/// Cross-chunk-referenced `Internal`/`Private` functions and data objects are renamed with
/// a compact hidden `__wzs_<m_idx>_<hash16>` symbol and promoted to `Linkage::External`
/// with `Visibility::Hidden` before calling `compact_single_module`, while function/data
/// aliases stay co-located with their targets.
pub fn split_oversized_modules(
    inputs: Vec<LtoInputModule>,
    max_funcs: usize,
    max_insts: usize,
) -> Vec<LtoInputModule> {
    let oversized_count = inputs
        .iter()
        .filter(|im| {
            im.ir.functions.len() > 1
                && (im.ir.functions.len() > max_funcs || module_inst_weight(&im.ir) > max_insts)
        })
        .count();
    if oversized_count == 0 {
        return inputs;
    }

    let mut reserved_names: FxHashSet<String> = FxHashSet::default();
    for im in &inputs {
        for f in &im.ir.functions {
            reserved_names.insert(f.name.clone());
        }
        for a in &im.ir.aliases {
            reserved_names.insert(a.name.clone());
        }
        for e in &im.ir.extern_funcs {
            reserved_names.insert(e.name.clone());
        }
        for d in &im.ir.data_objects {
            reserved_names.insert(d.name.clone());
        }
    }

    if oversized_count == 1 {
        let mut out = Vec::with_capacity(inputs.len());
        for (m_idx, im) in inputs.into_iter().enumerate() {
            out.extend(split_single_module(
                m_idx,
                im,
                max_funcs,
                max_insts,
                &reserved_names,
            ));
        }
        return out;
    }

    let n_inputs = inputs.len();
    let mut results: Vec<Option<Vec<LtoInputModule>>> = (0..n_inputs).map(|_| None).collect();
    let mut work: VecDeque<(usize, LtoInputModule)> = VecDeque::with_capacity(oversized_count);
    for (m_idx, im) in inputs.into_iter().enumerate() {
        let fn_count = im.ir.functions.len();
        if fn_count <= 1 || (fn_count <= max_funcs && module_inst_weight(&im.ir) <= max_insts) {
            results[m_idx] = Some(vec![im]);
        } else {
            work.push_back((m_idx, im));
        }
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
        .min(work.len())
        .max(1);
    let queue = Mutex::new(work);
    let base_reserved = &reserved_names;
    let batches: Vec<Vec<(usize, Vec<LtoInputModule>)>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for _ in 0..workers.saturating_sub(1) {
            handles.push(scope.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                    let Some((m_idx, im)) = next else {
                        break;
                    };
                    local.push((
                        m_idx,
                        split_single_module(m_idx, im, max_funcs, max_insts, base_reserved),
                    ));
                }
                local
            }));
        }
        let mut local = Vec::new();
        loop {
            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            let Some((m_idx, im)) = next else {
                break;
            };
            local.push((
                m_idx,
                split_single_module(m_idx, im, max_funcs, max_insts, base_reserved),
            ));
        }
        let mut out = Vec::with_capacity(workers);
        out.push(local);
        for h in handles {
            out.push(h.join().expect("split_oversized_modules worker panicked"));
        }
        out
    });
    for batch in batches {
        for (m_idx, chunks) in batch {
            results[m_idx] = Some(chunks);
        }
    }
    let mut out = Vec::with_capacity(n_inputs);
    for chunks in results.into_iter().flatten() {
        out.extend(chunks);
    }
    out
}

pub(super) fn split_single_module(
    m_idx: usize,
    mut im: LtoInputModule,
    max_funcs: usize,
    max_insts: usize,
    base_reserved: &FxHashSet<String>,
) -> Vec<LtoInputModule> {
    let fn_count = im.ir.functions.len();
    let total_insts = module_inst_weight(&im.ir);
    if fn_count <= 1 || (fn_count <= max_funcs && total_insts <= max_insts) {
        return vec![im];
    }

    // Per-module fresh names use compact semantic tokens (`__wz_sro_` for anonymous rodata,
    // `__wz_sfn_` for Rust-mangled functions, and `__wzs_` otherwise), so distinct `m_idx`
    // values are disjoint across threads while preserving rodata/mangling classification.
    let mut local_reserved: FxHashSet<String> = FxHashSet::default();
    let mut fresh_name = |base: &str, tag: char, item_idx: usize| {
        let mut hasher = blake3::Hasher::new();
        hasher.update(base.as_bytes());
        hasher.update(&[tag as u8]);
        hasher.update(&(m_idx as u64).to_le_bytes());
        hasher.update(&(item_idx as u64).to_le_bytes());
        let hex = hasher.finalize().to_hex();
        let hash16 = &hex[..16];
        let prefix = if tag == 'd' && is_safe_anon_rodata_name(base) {
            "__wz_sro_"
        } else if tag == 'f' && is_rust_or_promoted_mangled(base) {
            "__wz_sfn_"
        } else {
            "__wzs_"
        };
        let mut cand = format!("{prefix}{m_idx:x}_{hash16}");
        let mut n = 1u32;
        while base_reserved.contains(&cand) || !local_reserved.insert(cand.clone()) {
            cand = format!("{prefix}{m_idx:x}_{hash16}_{n}");
            n += 1;
        }
        cand
    };

    let mut out = Vec::new();
    {
        let k_by_fn = fn_count.div_ceil(max_funcs.max(1));
        let k_by_inst = total_insts.div_ceil(max_insts.max(1));
        let k = k_by_fn.max(k_by_inst).clamp(2, 32).min(fn_count);

        // 1. Greedy LPT assignment of functions weighted by superlinear cost.
        let mut order: Vec<(usize, usize)> = im
            .ir
            .functions
            .iter()
            .enumerate()
            .map(|(fi, f)| (fi, fn_inst_weight(f.insts.len())))
            .collect();
        order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut chunk_loads = vec![0usize; k];
        let mut fn_chunk = vec![0usize; fn_count];
        for (fi, w) in order {
            let best = chunk_loads
                .iter()
                .enumerate()
                .min_by_key(|&(c, &lw)| (lw, c))
                .map(|(c, _)| c)
                .unwrap();
            fn_chunk[fi] = best;
            chunk_loads[best] += w;
        }

        // 2. Keep function aliases co-located with their target function.
        let mut alias_chunk = vec![0usize; im.ir.aliases.len()];
        for (ai, alias) in im.ir.aliases.iter().enumerate() {
            if let Some(FuncEntry::Defined(tfi)) = im.ir.func_index.get(alias.target.index()).copied()
            {
                alias_chunk[ai] = fn_chunk[tfi as usize];
            }
        }

        // 3. Assign non-extern data objects: keep data aliases & their targets in chunk 0,
        //    private data referenced by a single function chunk in that chunk, else chunk 0.
        let data_count = im.ir.data_objects.len();
        let mut data_alias_nodes: FxHashSet<usize> = FxHashSet::default();
        let mut data_alias_idx: FxHashMap<DataId, usize> = FxHashMap::default();
        for (idx, &(aid, tid, _, _)) in im.meta.data_aliases.iter().enumerate() {
            data_alias_nodes.insert(aid.index());
            data_alias_nodes.insert(tid.index());
            data_alias_idx.insert(aid, idx);
        }
        let mut data_chunk_mask: Vec<Option<usize>> = vec![None; data_count];
        let mut shared_data: Vec<bool> = vec![false; data_count];
        let mut cross_fn: Vec<bool> = vec![false; fn_count];
        let mut cross_data: Vec<bool> = vec![false; data_count];

        let mut mark_data_use = |di: usize, c: usize| {
            let did = DataId::from_usize(di);
            if di >= data_count
                || (im.meta.extern_data.contains(&did) && !data_alias_idx.contains_key(&did))
            {
                return;
            }
            match data_chunk_mask[di] {
                None => data_chunk_mask[di] = Some(c),
                Some(prev) if prev != c => shared_data[di] = true,
                _ => {}
            }
        };

        for (fi, func) in im.ir.functions.iter().enumerate() {
            let c = fn_chunk[fi];
            let (direct, addr, dids) = collect_function_global_refs(func);
            for fid in direct.into_iter().chain(addr) {
                if let Some(FuncEntry::Defined(tfi)) = im.ir.func_index.get(fid.index()).copied()
                    && fn_chunk[tfi as usize] != c
                {
                    cross_fn[tfi as usize] = true;
                }
            }
            for did in dids {
                mark_data_use(did.index(), c);
            }
        }

        let mut data_chunk = vec![0usize; data_count];
        let used_set: FxHashSet<String> = im.meta.used_symbols.iter().cloned().collect();
        for di in 0..data_count {
            let did = DataId::from_usize(di);
            if im.meta.extern_data.contains(&did) && !data_alias_idx.contains_key(&did) {
                continue;
            }
            let pinned_zero = data_alias_nodes.contains(&di)
                || shared_data[di]
                || used_set.contains(&im.ir.data_objects[di].name)
                || im.meta
                    .data_link_sections
                    .get(&did)
                    .is_some_and(|s| is_root_link_section(s));
            data_chunk[di] = if pinned_zero {
                0
            } else {
                data_chunk_mask[di].unwrap_or(0)
            };
        }

        // 4. Detect cross-chunk references from data relocs and function references to data.
        for (fi, func) in im.ir.functions.iter().enumerate() {
            let c = fn_chunk[fi];
            let (_, _, dids) = collect_function_global_refs(func);
            for did in dids {
                let di = did.index();
                if di < data_count
                    && (!im.meta.extern_data.contains(&did) || data_alias_idx.contains_key(&did))
                    && data_chunk[di] != c
                {
                    cross_data[di] = true;
                }
            }
        }
        for di in 0..data_count {
            let did = DataId::from_usize(di);
            if im.meta.extern_data.contains(&did) && !data_alias_idx.contains_key(&did) {
                continue;
            }
            let c = data_chunk[di];
            for r in &im.ir.data_objects[di].relocs {
                match r.target {
                    GlobalRef::Func(fid) => {
                        if let Some(FuncEntry::Defined(tfi)) =
                            im.ir.func_index.get(fid.index()).copied()
                            && fn_chunk[tfi as usize] != c
                        {
                            cross_fn[tfi as usize] = true;
                        }
                    }
                    GlobalRef::Data(tdid) => {
                        let tdi = tdid.index();
                        if tdi < data_count
                            && (!im.meta.extern_data.contains(&tdid)
                                || data_alias_idx.contains_key(&tdid))
                            && data_chunk[tdi] != c
                        {
                            cross_data[tdi] = true;
                        }
                    }
                }
            }
        }

        // 5. Promote cross-chunk Internal/Private symbols to globally unique External names.
        let mut renamed_used: FxHashMap<String, String> = FxHashMap::default();
        for (fi, f) in im.ir.functions.iter_mut().enumerate() {
            if cross_fn[fi] && is_local_linkage(f.meta.linkage) {
                let old = std::mem::take(&mut f.name);
                let new_name = fresh_name(&old, 'f', fi);
                if used_set.contains(&old) {
                    renamed_used.insert(old, new_name.clone());
                }
                f.name = new_name;
                f.meta.linkage = Linkage::External;
                f.meta.visibility = Visibility::Hidden;
            }
        }
        for (di, d) in im.ir.data_objects.iter_mut().enumerate() {
            let did = DataId::from_usize(di);
            if !cross_data[di]
                || (im.meta.extern_data.contains(&did) && !data_alias_idx.contains_key(&did))
            {
                continue;
            }
            let eff_link = data_alias_idx
                .get(&did)
                .map(|&idx| im.meta.data_aliases[idx].2)
                .unwrap_or(d.linkage);
            if is_local_linkage(eff_link) {
                let old = std::mem::take(&mut d.name);
                let new_name = fresh_name(&old, 'd', di);
                if used_set.contains(&old) {
                    renamed_used.insert(old, new_name.clone());
                }
                d.name = new_name;
                d.linkage = Linkage::External;
                d.visibility = Visibility::Hidden;
                if let Some(&idx) = data_alias_idx.get(&did) {
                    im.meta.data_aliases[idx].2 = Linkage::External;
                    im.meta.data_aliases[idx].3 = Visibility::Hidden;
                }
            }
        }
        if !renamed_used.is_empty() {
            for sym in &mut im.meta.used_symbols {
                if let Some(new_name) = renamed_used.get(sym) {
                    *sym = new_name.clone();
                }
            }
        }

        // 6. Materialize one compacted `LtoInputModule` per non-empty chunk directly in O(N)
        //    total (moving each function/alias/data object once with zero full-module clones).
        let target = im.ir.target;
        let old_func_index = std::mem::take(&mut im.ir.func_index);
        let mut old_funcs: Vec<Option<Function>> =
            std::mem::take(&mut im.ir.functions).into_iter().map(Some).collect();
        let old_exts: Vec<wz_ir::ExternFunc> = std::mem::take(&mut im.ir.extern_funcs);
        let mut old_aliases: Vec<Option<wz_ir::FuncAlias>> =
            std::mem::take(&mut im.ir.aliases).into_iter().map(Some).collect();
        let mut old_data: Vec<Option<DataObject>> =
            std::mem::take(&mut im.ir.data_objects).into_iter().map(Some).collect();
        let mut old_global_asm = Some(std::mem::take(&mut im.ir.global_asm));
        let old_fn_secs = std::mem::take(&mut im.meta.fn_link_sections);
        let old_data_secs = std::mem::take(&mut im.meta.data_link_sections);
        let old_fn_aligns = std::mem::take(&mut im.meta.fn_aligns);
        let old_data_aliases = std::mem::take(&mut im.meta.data_aliases);
        let old_used = std::mem::take(&mut im.meta.used_symbols);
        let old_ext_data = std::mem::take(&mut im.meta.extern_data);
        let old_dllimport_funcs = std::mem::take(&mut im.meta.dllimport_funcs);
        let old_dllimport_data = std::mem::take(&mut im.meta.dllimport_data);
        let old_dllexport_funcs = std::mem::take(&mut im.meta.dllexport_funcs);
        let old_dllexport_data = std::mem::take(&mut im.meta.dllexport_data);
        let old_dllexport_func_aliases = std::mem::take(&mut im.meta.dllexport_func_aliases);

        // Record metadata for external stubs without keeping full function bodies alive.
        struct FnStubMeta {
            name: String,
            sig: wz_ir::Signature,
            linkage: Linkage,
            visibility: Visibility,
            import_module: Option<String>,
        }
        let fn_stubs: Vec<FnStubMeta> = old_func_index
            .iter()
            .map(|entry| match *entry {
                FuncEntry::Defined(fi) => {
                    let f = old_funcs[fi as usize].as_ref().unwrap();
                    FnStubMeta {
                        name: f.name.clone(),
                        sig: f.sig.clone(),
                        linkage: Linkage::External,
                        visibility: f.meta.visibility,
                        import_module: None,
                    }
                }
                FuncEntry::Extern(ei) => {
                    let e = &old_exts[ei as usize];
                    FnStubMeta {
                        name: e.name.clone(),
                        sig: e.sig.clone(),
                        linkage: e.linkage,
                        visibility: e.visibility,
                        import_module: e.import_module.clone(),
                    }
                }
            })
            .collect();
        let data_stubs: Vec<(String, u32, DataSection, bool, Linkage, Visibility)> = old_data
            .iter()
            .enumerate()
            .map(|(di, opt)| {
                let d = opt.as_ref().unwrap();
                let did = DataId::from_usize(di);
                let is_def = !old_ext_data.contains(&did) || data_alias_idx.contains_key(&did);
                let stub_linkage = if is_def || d.linkage == Linkage::AvailableExternally {
                    Linkage::External
                } else {
                    d.linkage
                };
                (
                    d.name.clone(),
                    d.align,
                    d.section,
                    d.writable,
                    stub_linkage,
                    d.visibility,
                )
            })
            .collect();

        let mut chunk_fns: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut chunk_aliases: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut chunk_data: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (fi, &c) in fn_chunk.iter().enumerate() {
            chunk_fns[c].push(fi);
        }
        for (ai, &c) in alias_chunk.iter().enumerate() {
            chunk_aliases[c].push(ai);
        }
        for (di, &c) in data_chunk.iter().enumerate() {
            let did = DataId::from_usize(di);
            if !old_ext_data.contains(&did) || data_alias_idx.contains_key(&did) {
                chunk_data[c].push(di);
            }
        }

        for c in 0..k {
            if chunk_fns[c].is_empty() && chunk_aliases[c].is_empty() && chunk_data[c].is_empty() {
                continue;
            }
            let mut sub_ir = Module::new(target);
            if c == 0
                && let Some(ga) = old_global_asm.take()
            {
                sub_ir.global_asm = ga;
            }
            let mut sub_meta = WzModuleMeta {
                module_name: format!("{}.s{c}", im.meta.module_name),
                ..WzModuleMeta::default()
            };
            let mut f_map: HashMap<FuncId, FuncId> = HashMap::new();
            let mut d_map: HashMap<DataId, DataId> = HashMap::new();
            let mut ref_fids: Vec<FuncId> = Vec::new();
            let mut seen_ref_fids: FxHashSet<FuncId> = FxHashSet::default();
            let mut ref_dids: Vec<DataId> = Vec::new();
            let mut seen_ref_dids: FxHashSet<DataId> = FxHashSet::default();

            let mut surviving: FxHashSet<String> = FxHashSet::default();

            // Move owned functions directly into `sub_ir`.
            for &fi in &chunk_fns[c] {
                let mut f = old_funcs[fi].take().unwrap();
                let old_fid = f.id;
                let new_fid = FuncId::from_usize(sub_ir.func_index.len());
                let new_fi = sub_ir.functions.len() as u32;
                f_map.insert(old_fid, new_fid);
                if let Some(sec) = old_fn_secs.get(&old_fid) {
                    sub_meta.fn_link_sections.insert(new_fid, sec.clone());
                }
                if let Some(&align) = old_fn_aligns.get(&old_fid) {
                    sub_meta.fn_aligns.insert(new_fid, align);
                }
                if old_dllexport_funcs.contains(&old_fid) {
                    sub_meta.dllexport_funcs.insert(new_fid);
                }
                let (direct, addr, dids) = collect_function_global_refs(&f);
                for rfid in direct.into_iter().chain(addr) {
                    if seen_ref_fids.insert(rfid) {
                        ref_fids.push(rfid);
                    }
                }
                for rdid in dids {
                    if seen_ref_dids.insert(rdid) {
                        ref_dids.push(rdid);
                    }
                }
                surviving.insert(f.name.clone());
                f.id = new_fid;
                sub_ir.functions.push(f);
                sub_ir.func_index.push(FuncEntry::Defined(new_fi));
            }

            // Move owned function aliases directly into `sub_ir`.
            for &ai in &chunk_aliases[c] {
                let a = old_aliases[ai].take().unwrap();
                if seen_ref_fids.insert(a.target) {
                    ref_fids.push(a.target);
                }
                if old_dllexport_func_aliases.contains(&a.name) {
                    sub_meta.dllexport_func_aliases.insert(a.name.clone());
                }
                surviving.insert(a.name.clone());
                sub_ir.aliases.push(a);
            }

            // Move owned data objects directly into `sub_ir`.
            for &di in &chunk_data[c] {
                let old_did = DataId::from_usize(di);
                let mut d = old_data[di].take().unwrap();
                let new_did = DataId::from_usize(sub_ir.data_objects.len());
                d.id = new_did;
                d_map.insert(old_did, new_did);
                if let Some(sec) = old_data_secs.get(&old_did) {
                    sub_meta.data_link_sections.insert(new_did, sec.clone());
                }
                if old_dllexport_data.contains(&old_did) {
                    sub_meta.dllexport_data.insert(new_did);
                }
                for r in &d.relocs {
                    match r.target {
                        GlobalRef::Func(rfid) => {
                            if seen_ref_fids.insert(rfid) {
                                ref_fids.push(rfid);
                            }
                        }
                        GlobalRef::Data(rdid) => {
                            if seen_ref_dids.insert(rdid) {
                                ref_dids.push(rdid);
                            }
                        }
                    }
                }
                surviving.insert(d.name.clone());
                sub_ir.data_objects.push(d);
            }

            // Synthesize extern declarations only for cross-chunk/external refs used by this chunk.
            for rfid in ref_fids {
                if f_map.contains_key(&rfid) {
                    continue;
                }
                let Some(stub) = fn_stubs.get(rfid.index()) else {
                    continue;
                };
                let new_fid = FuncId::from_usize(sub_ir.func_index.len());
                let new_ei = sub_ir.extern_funcs.len() as u32;
                f_map.insert(rfid, new_fid);
                sub_ir.extern_funcs.push(wz_ir::ExternFunc {
                    id: new_fid,
                    name: stub.name.clone(),
                    sig: stub.sig.clone(),
                    linkage: stub.linkage,
                    visibility: stub.visibility,
                    import_module: stub.import_module.clone(),
                });
                sub_ir.func_index.push(FuncEntry::Extern(new_ei));
                if matches!(old_func_index.get(rfid.index()), Some(FuncEntry::Extern(_)))
                    && old_dllimport_funcs.contains(&rfid)
                {
                    sub_meta.dllimport_funcs.insert(new_fid);
                }
            }
            for rdid in ref_dids {
                if d_map.contains_key(&rdid) {
                    continue;
                }
                let Some((name, align, section, writable, linkage, visibility)) =
                    data_stubs.get(rdid.index())
                else {
                    continue;
                };
                let new_did = DataId::from_usize(sub_ir.data_objects.len());
                d_map.insert(rdid, new_did);
                sub_meta.extern_data.insert(new_did);
                if old_ext_data.contains(&rdid)
                    && !data_alias_idx.contains_key(&rdid)
                    && old_dllimport_data.contains(&rdid)
                {
                    sub_meta.dllimport_data.insert(new_did);
                }
                sub_ir.data_objects.push(DataObject {
                    id: new_did,
                    name: name.clone(),
                    align: *align,
                    section: *section,
                    bytes: Vec::new(),
                    relocs: Vec::new(),
                    writable: *writable,
                    linkage: *linkage,
                    visibility: *visibility,
                });
            }

            // Remap operands, aliases, data relocs, and data_aliases sparsely.
            for f in &mut sub_ir.functions {
                remap_function_globals_sparse(f, &f_map, &d_map);
            }
            for a in &mut sub_ir.aliases {
                if let Some(&nf) = f_map.get(&a.target) {
                    a.target = nf;
                }
            }
            for d in &mut sub_ir.data_objects {
                for r in &mut d.relocs {
                    r.target = match r.target {
                        GlobalRef::Func(fid) => {
                            GlobalRef::Func(f_map.get(&fid).copied().unwrap_or(fid))
                        }
                        GlobalRef::Data(did) => {
                            GlobalRef::Data(d_map.get(&did).copied().unwrap_or(did))
                        }
                    };
                }
            }
            if c == 0 {
                for &(aid, tid, l, v) in &old_data_aliases {
                    if let (Some(&na), Some(&nt)) = (d_map.get(&aid), d_map.get(&tid)) {
                        // Keep real `data_alias` ids marked external in wz-ir per `cx.rs` / `driver.rs`.
                        sub_meta.extern_data.insert(na);
                        if !old_ext_data.contains(&tid) || data_alias_idx.contains_key(&tid) {
                            sub_meta.data_aliases.push((na, nt, l, v));
                        }
                    }
                }
            }
            for sym in &old_used {
                if surviving.contains(sym) {
                    sub_meta.used_symbols.push(sym.clone());
                }
            }

            out.push(LtoInputModule {
                crate_name: im.crate_name.clone(),
                is_local: im.is_local,
                ir: sub_ir,
                meta: sub_meta,
            });
        }
    }
    out
}

/// Greedily packs `modules` into at most `target_parts` balanced partitions, splitting
/// oversized single-CGU crates first so all cores stay busy, then weighting by IR
/// instruction count for even tail latency while keeping deterministic ordering.
pub fn partition_modules_balanced(
    modules: Vec<LtoInputModule>,
    target_parts: usize,
) -> Result<Vec<(Module, WzModuleMeta)>, String> {
    partition_modules_balanced_inner(modules, target_parts, false)
}

/// Faster counterpart of [`partition_modules_balanced`] for callers whose input modules
/// were already globally disambiguated (e.g. via [`select_reachable_modules`]).
pub fn partition_modules_balanced_disambiguated(
    modules: Vec<LtoInputModule>,
    target_parts: usize,
) -> Result<Vec<(Module, WzModuleMeta)>, String> {
    partition_modules_balanced_inner(modules, target_parts, true)
}

#[inline]
pub(super) const fn opt_level_speed_rank(level: OptLevel) -> u8 {
    match level {
        OptLevel::None => 0,
        OptLevel::MinSize => 1,
        OptLevel::Size => 2,
        OptLevel::Less => 3,
        OptLevel::Default => 4,
        OptLevel::Aggressive => 5,
    }
}

/// Returns the stronger speed-optimization level between `a` and `b`
/// (`Aggressive > Default > Less > Size > MinSize > None`).
#[inline]
pub const fn prefer_higher_opt_level(a: OptLevel, b: OptLevel) -> OptLevel {
    if opt_level_speed_rank(a) >= opt_level_speed_rank(b) {
        a
    } else {
        b
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(super) enum ModuleOptTier {
    Speed,
    Less,
    Size,
    None,
}

pub(super) fn classify_module_opt_tier(ir: &Module) -> ModuleOptTier {
    let mut speed_insts = 0usize;
    let mut size_insts = 0usize;
    let mut less_insts = 0usize;
    let mut none_insts = 0usize;
    for f in &ir.functions {
        if f.meta.linkage == Linkage::AvailableExternally {
            continue;
        }
        let w = f.insts.len().max(1);
        match f.meta.opt_level {
            OptLevel::Aggressive | OptLevel::Default => speed_insts += w,
            OptLevel::Size | OptLevel::MinSize => size_insts += w,
            OptLevel::Less => less_insts += w,
            OptLevel::None => none_insts += w,
        }
    }
    if speed_insts > 0 && speed_insts >= size_insts && speed_insts >= less_insts {
        ModuleOptTier::Speed
    } else if size_insts > 0 && size_insts >= less_insts {
        ModuleOptTier::Size
    } else if less_insts > 0 {
        ModuleOptTier::Less
    } else if none_insts > 0 {
        ModuleOptTier::None
    } else {
        ModuleOptTier::Size
    }
}

/// Returns `true` if `inputs` mixes speed-optimized (`-O2`/`-O3`/`#[optimize(speed)]`)
/// modules with size-optimized (`-Os`/`-Oz`) modules so LTO keeps them in distinct
/// optimization partitions instead of collapsing into one `-Os` FatLTO module.
pub fn has_mixed_speed_and_size_modules(inputs: &[LtoInputModule]) -> bool {
    let mut has_speed = false;
    let mut has_size = false;
    for m in inputs {
        if m.ir.functions.is_empty() {
            continue;
        }
        match classify_module_opt_tier(&m.ir) {
            ModuleOptTier::Speed => has_speed = true,
            ModuleOptTier::Size => has_size = true,
            _ => {}
        }
        if has_speed && has_size {
            return true;
        }
    }
    false
}

/// Computes the effective partition-level [`OptLevel`] for post-LTO optimization of `ir`
/// given the root session's `base_opt`.
///
/// When a `-Os`/`-Oz` (or `-O1`) root links a speed-optimized hot dependency (`-O2`/`-O3`
/// or `#[optimize(speed)]` partition), returns that partition's preserved speed [`OptLevel`]
/// so the hot dependency is never downgraded to `-Os`/`-Oz`.
pub fn effective_partition_opt_level(ir: &Module, base_opt: OptLevel) -> OptLevel {
    if !matches!(base_opt, OptLevel::Size | OptLevel::MinSize | OptLevel::Less) {
        return base_opt;
    }
    let mut speed_insts = 0usize;
    let mut non_speed_insts = 0usize;
    let mut max_speed: Option<OptLevel> = None;
    for f in &ir.functions {
        if f.meta.linkage == Linkage::AvailableExternally {
            continue;
        }
        let w = f.insts.len().max(1);
        match f.meta.opt_level {
            OptLevel::Aggressive | OptLevel::Default => {
                speed_insts += w;
                max_speed = Some(match max_speed {
                    Some(prev) => prefer_higher_opt_level(prev, f.meta.opt_level),
                    None => f.meta.opt_level,
                });
            }
            _ => {
                non_speed_insts += w;
            }
        }
    }
    if let Some(speed) = max_speed
        && speed_insts >= non_speed_insts
    {
        speed
    } else {
        base_opt
    }
}

pub(super) fn partition_modules_balanced_inner(
    modules: Vec<LtoInputModule>,
    target_parts: usize,
    already_disambiguated: bool,
) -> Result<Vec<(Module, WzModuleMeta)>, String> {
    if modules.is_empty() {
        return Ok(Vec::new());
    }
    let part_count = target_parts.max(1);
    let total_funcs: usize = modules.iter().map(|m| m.ir.functions.len()).sum();
    let total_insts: usize = modules.iter().map(|m| module_inst_weight(&m.ir)).sum();
    let split_max_funcs = (total_funcs / (part_count * 2)).clamp(200, 1000);
    let split_max_insts = (total_insts / (part_count * 2)).clamp(8000, 64000);
    let mut modules = if part_count > 1 {
        split_oversized_modules(modules, split_max_funcs, split_max_insts)
    } else {
        modules
    };
    let part_count = part_count.min(modules.len());

    // Deterministic ordering: opt tier, crate_name, largest instruction weight first.
    modules.sort_by(|a, b| {
        classify_module_opt_tier(&a.ir)
            .cmp(&classify_module_opt_tier(&b.ir))
            .then_with(|| a.crate_name.cmp(&b.crate_name))
            .then_with(|| module_inst_weight(&b.ir).cmp(&module_inst_weight(&a.ir)))
            .then_with(|| a.meta.module_name.cmp(&b.meta.module_name))
    });

    // Group contiguous same-(tier, crate_name) modules into crate buckets capped at ~0.5
    // partition share in BOTH weight and function count so oversized-split chunks and many
    // small CGUs distribute evenly instead of re-clumping into one straggler partition.
    let bucket_inst_cap = (total_insts / (part_count * 2)).max(4000);
    let bucket_func_cap = (total_funcs / (part_count * 2)).max(250);
    let mut buckets: Vec<(ModuleOptTier, usize, usize, Vec<LtoInputModule>)> = Vec::new();
    for m in modules {
        let tier = classify_module_opt_tier(&m.ir);
        let weight = module_inst_weight(&m.ir);
        let funcs = m.ir.functions.len();
        if let Some((b_tier, b_weight, b_funcs, b_vec)) = buckets.last_mut()
            && *b_tier == tier
            && b_vec[0].crate_name == m.crate_name
            && *b_weight + weight <= bucket_inst_cap
            && *b_funcs + funcs <= bucket_func_cap
        {
            *b_weight += weight;
            *b_funcs += funcs;
            b_vec.push(m);
        } else {
            buckets.push((tier, weight, funcs, vec![m]));
        }
    }

    // Check if inputs span multiple opt tiers (e.g. `-Os`/`-Oz` root + `-O3` hot dependency).
    // When homogeneous (the 99% case), run the exact single-tier greedy LPT bin packer.
    // When heterogeneous, partition each opt tier into disjoint bins so speed-optimized hot
    // dependencies are never merged into size-optimized root partitions.
    let distinct_tiers: Vec<ModuleOptTier> = {
        let mut ts: Vec<ModuleOptTier> = buckets.iter().map(|b| b.0).collect();
        ts.sort();
        ts.dedup();
        ts
    };

    let non_empty: Vec<Vec<LtoInputModule>> = if distinct_tiers.len() <= 1 {
        buckets.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
        let actual_parts = part_count.min(buckets.len());
        let mut bins: Vec<(usize, Vec<LtoInputModule>)> =
            (0..actual_parts).map(|_| (0usize, Vec::new())).collect();
        for (_, w, _, b_mods) in buckets {
            let lightest = bins
                .iter()
                .enumerate()
                .min_by_key(|(idx, (bw, _))| (*bw, *idx))
                .map(|(idx, _)| idx)
                .unwrap();
            bins[lightest].0 += w;
            bins[lightest].1.extend(b_mods);
        }
        bins.into_iter()
            .map(|(_, group)| group)
            .filter(|g| !g.is_empty())
            .collect()
    } else {
        let total_bins = part_count.max(distinct_tiers.len()).min(buckets.len());
        let tier_weights: Vec<(ModuleOptTier, usize, usize)> = distinct_tiers
            .iter()
            .map(|&t| {
                let w: usize = buckets
                    .iter()
                    .filter(|b| b.0 == t)
                    .map(|b| b.1.max(1))
                    .sum();
                let nb = buckets.iter().filter(|b| b.0 == t).count();
                (t, w, nb)
            })
            .collect();
        let sum_w: usize = tier_weights.iter().map(|&(_, w, _)| w).sum::<usize>().max(1);
        let mut tier_alloc: Vec<(ModuleOptTier, usize)> = tier_weights
            .iter()
            .map(|&(t, w, nb)| {
                let share = ((w as u128 * total_bins as u128) / sum_w as u128) as usize;
                (t, share.clamp(1, nb))
            })
            .collect();
        // Clamp total allocated bins if rounding pushed past `total_bins`.
        while tier_alloc.iter().map(|&(_, n)| n).sum::<usize>() > total_bins {
            if let Some((_, n)) = tier_alloc
                .iter_mut()
                .filter(|(_, n)| *n > 1)
                .max_by_key(|(_, n)| *n)
            {
                *n -= 1;
            } else {
                break;
            }
        }
        let mut groups_out: Vec<Vec<LtoInputModule>> = Vec::new();
        for (tier, t_bins) in tier_alloc {
            let mut t_buckets: Vec<(usize, usize, Vec<LtoInputModule>)> = buckets
                .iter_mut()
                .filter(|b| b.0 == tier)
                .map(|b| (b.1, b.2, std::mem::take(&mut b.3)))
                .filter(|b| !b.2.is_empty())
                .collect();
            t_buckets.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            let k = t_bins.min(t_buckets.len()).max(1);
            let mut bins: Vec<(usize, Vec<LtoInputModule>)> =
                (0..k).map(|_| (0usize, Vec::new())).collect();
            for (w, _, b_mods) in t_buckets {
                let lightest = bins
                    .iter()
                    .enumerate()
                    .min_by_key(|(idx, (bw, _))| (*bw, *idx))
                    .map(|(idx, _)| idx)
                    .unwrap();
                bins[lightest].0 += w;
                bins[lightest].1.extend(b_mods);
            }
            for (_, g) in bins {
                if !g.is_empty() {
                    groups_out.push(g);
                }
            }
        }
        groups_out
    };
    if non_empty.len() <= 1 {
        let mut out = Vec::with_capacity(non_empty.len());
        for group in non_empty {
            out.push(merge_lto_modules_inner(group, None, already_disambiguated)?);
        }
        return Ok(out);
    }

    // Merge disjoint partition bins concurrently in deterministic bin order.
    let results: Vec<Result<(Module, WzModuleMeta), String>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(non_empty.len());
        for group in non_empty {
            handles.push(scope.spawn(move || {
                merge_lto_modules_inner(group, None, already_disambiguated)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("LTO partition merge worker panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(results.len());
    for res in results {
        out.push(res?);
    }
    Ok(out)
}

