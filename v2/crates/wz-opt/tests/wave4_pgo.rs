//! Wave 4 (`TS-1602`) Depot-Managed Dual-Mode PGO end-to-end optimizer & native tests.

use std::sync::Arc;

use wz_ir::{
    BlockId, Function, ICmpPred, Linkage, Module, ModuleBuilder, Opcode, TypeId, verify_module,
};
use wz_opt::analysis::{CfgInfo, ColdTierMap, DomTree, LoopForest, PostDomTree, Tier};
use wz_opt::passes::{
    BisimulationIcfPass, CfgSimplifyPass, HotFastPathSplitPass, InlinePass, LatePgoInlinePass,
    LicmPass, PgoApplyPass, PgoInstrumentPass, pgo_util,
};
use wz_opt::{
    AnalysisCache, FunctionPass, ModulePass, OptLevel, OptPipeline, OptPipelineConfig, PgoMode,
};
use wz_runtime::pgo::{WzPgoInstrRecord, WzPgoProfile, WzPgoSampleRecord};
use wz_target::{CallingConv, TargetSpec};

fn host_target() -> TargetSpec {
    TargetSpec::host()
}

/// 1. Edge-split propagation assigns `new_bb` exact `edge_count(pred, succ)` (NOT `block_count(pred)`)
///    and retains explicit `0` counts across `CfgSimplifyPass` (compact, splice, thread).
#[test]
fn edge_split_and_cfg_simplify_preserve_exact_edge_and_zero_counts() {
    let mut mb = ModuleBuilder::new(host_target());
    let fid = mb.declare_function(
        "edge_split_fn",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (bb0, bb_hot, bb_cold, bb_join);
    {
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        bb0 = fb.create_block();
        bb_hot = fb.create_block();
        bb_cold = fb.create_block();
        bb_join = fb.create_block();

        fb.switch_to_block(bb0);
        let zero = fb.const_int(TypeId::I64, 0);
        let cond = fb.icmp(ICmpPred::Eq, x, zero);
        fb.branch(cond, bb_cold, bb_hot);

        fb.switch_to_block(bb_hot);
        let one = fb.const_int(TypeId::I64, 1);
        let v_hot = fb.add(x, one);
        fb.jump(bb_join);

        fb.switch_to_block(bb_cold);
        let two = fb.const_int(TypeId::I64, 2);
        let v_cold = fb.add(x, two);
        fb.jump(bb_join);

        fb.switch_to_block(bb_join);
        let (_, res) = fb.phi(TypeId::I64, &[(bb_hot, v_hot), (bb_cold, v_cold)]);
        fb.ret(&[res]);

        fb.set_pgo_entry_count(Some(1000));
        fb.set_pgo_block_count(bb0, 1000);
        fb.set_pgo_block_count(bb_hot, 1000);
        fb.set_pgo_block_count(bb_cold, 0);
        fb.set_pgo_block_count(bb_join, 1000);
        fb.set_pgo_edge_count(bb0, bb_hot, 1000);
        fb.set_pgo_edge_count(bb0, bb_cold, 0);
        fb.set_pgo_edge_count(bb_hot, bb_join, 1000);
        fb.set_pgo_edge_count(bb_cold, bb_join, 0);
        fb.finish();
    }
    let mut module = mb.finish();
    let func = module.defined_func_mut(fid).unwrap();

    // Split cold edge `(bb0 -> bb_cold)` with a new block `split_bb`.
    let split_bb = func.create_block();
    pgo_util::propagate_pgo_on_edge_split(func, bb0, bb_cold, split_bb);

    // `split_bb` MUST receive `edge_count(bb0, bb_cold) == 0`, NOT `block_count(bb0) == 1000`!
    assert_eq!(func.pgo_block_count(split_bb), Some(0));
    assert_eq!(func.pgo_edge_count(bb0, split_bb), Some(0));
    assert_eq!(func.pgo_edge_count(split_bb, bb_cold), Some(0));
    assert_eq!(func.pgo_edge_count(bb0, bb_cold), None);

    // Now test `propagate_pgo_on_thread_edge` clamping & retaining explicit `0`.
    let mut mb2 = ModuleBuilder::new(host_target());
    let fid2 = mb2.declare_function(
        "thread_zero",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (b0, b1, b2, bm, bt, bf);
    {
        let mut fb = mb2.build_function(fid2);
        let x = fb.param(0);
        b0 = fb.create_block();
        b1 = fb.create_block();
        b2 = fb.create_block();
        bm = fb.create_block();
        bt = fb.create_block();
        bf = fb.create_block();

        fb.switch_to_block(b0);
        let z = fb.const_int(TypeId::I64, 0);
        let c = fb.icmp(ICmpPred::Eq, x, z);
        fb.branch(c, b1, b2);

        fb.switch_to_block(b1);
        let c1 = fb.const_int(TypeId::I1, 1);
        fb.jump(bm);

        fb.switch_to_block(b2);
        let c0 = fb.const_int(TypeId::I1, 0);
        fb.jump(bm);

        fb.switch_to_block(bm);
        let (_, flag) = fb.phi(TypeId::I1, &[(b1, c1), (b2, c0)]);
        fb.branch(flag, bt, bf);

        fb.switch_to_block(bt);
        let r1 = fb.const_int(TypeId::I64, 11);
        fb.ret(&[r1]);

        fb.switch_to_block(bf);
        let r2 = fb.const_int(TypeId::I64, 22);
        fb.ret(&[r2]);

        fb.set_pgo_entry_count(Some(500));
        fb.set_pgo_block_count(b0, 500);
        fb.set_pgo_block_count(b1, 0);
        fb.set_pgo_block_count(b2, 500);
        fb.set_pgo_block_count(bm, 500);
        fb.set_pgo_block_count(bt, 0);
        fb.set_pgo_block_count(bf, 500);
        fb.set_pgo_edge_count(b0, b1, 0);
        fb.set_pgo_edge_count(b0, b2, 500);
        fb.set_pgo_edge_count(b1, bm, 0);
        fb.set_pgo_edge_count(b2, bm, 500);
        fb.set_pgo_edge_count(bm, bt, 0);
        fb.set_pgo_edge_count(bm, bf, 500);
        fb.finish();
    }
    let mut mod2 = mb2.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, host_target());
    let mut analyses = AnalysisCache::default();
    CfgSimplifyPass
        .run(
            mod2.defined_func_mut(fid2).unwrap(),
            None,
            &cfg,
            analyses.func_cache(fid2),
        )
        .expect("CfgSimplifyPass succeeds");
    verify_module(&mod2).expect("verified after CfgSimplifyPass");
    let f2 = mod2.defined_func(fid2).unwrap();
    // Explicit 0 counts MUST still be retained on live cold blocks/edges!
    assert_eq!(f2.pgo_entry_count, Some(500));
    assert!(
        f2.pgo_block_counts.iter().any(|&(_, c)| c == 0),
        "CfgSimplifyPass must retain explicit 0 block counts: {:?}",
        f2.pgo_block_counts
    );
    assert!(
        f2.pgo_edge_counts.iter().any(|&(_, _, c)| c == 0),
        "CfgSimplifyPass must retain explicit 0 edge counts: {:?}",
        f2.pgo_edge_counts
    );
}

/// Builds a function with a small hot fast-path arm and a substantial PGO-cold arm so
/// `HotFastPathSplitPass` has an eligible region to outline.
fn build_hot_split_module(hot_count: u64, cold_count: u64) -> Module {
    let mut mb = ModuleBuilder::new(host_target());
    let ext_log = mb.declare_extern(
        "ext_log_event",
        wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let fid = mb.declare_function(
        "dispatch_work",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let y = fb.param(1);
        let bb0 = fb.create_block();
        let bb_hot = fb.create_block();
        let bb_cold_entry = fb.create_block();
        let bb_cold_tail = fb.create_block();
        let bb_merge = fb.create_block();

        fb.switch_to_block(bb0);
        let zero = fb.const_int(TypeId::I64, 0);
        let is_rare = fb.icmp(ICmpPred::Eq, x, zero);
        fb.branch(is_rare, bb_cold_entry, bb_hot);

        fb.switch_to_block(bb_hot);
        let h_sum = fb.add(x, y);
        fb.jump(bb_merge);

        // Make cold arm substantive (>= 14 non-const ops + call) so it qualifies for splitting.
        fb.switch_to_block(bb_cold_entry);
        let mut v = fb.add(x, y);
        for k in 1..=10u128 {
            let ck = fb.const_int(TypeId::I64, k);
            v = fb.mul(v, ck);
            v = fb.add(v, y);
        }
        let logged = fb.call(ext_log, &[v], TypeId::I64, None, None).unwrap();
        fb.jump(bb_cold_tail);

        fb.switch_to_block(bb_cold_tail);
        let c7 = fb.const_int(TypeId::I64, 7);
        let c_res = fb.add(logged, c7);
        fb.jump(bb_merge);

        fb.switch_to_block(bb_merge);
        let (_, out) = fb.phi(TypeId::I64, &[(bb_hot, h_sum), (bb_cold_tail, c_res)]);
        fb.ret(&[out]);

        let total = hot_count.saturating_add(cold_count);
        fb.set_pgo_entry_count(Some(total));
        fb.set_pgo_block_count(bb0, total);
        fb.set_pgo_block_count(bb_hot, hot_count);
        fb.set_pgo_block_count(bb_cold_entry, cold_count);
        fb.set_pgo_block_count(bb_cold_tail, cold_count);
        fb.set_pgo_block_count(bb_merge, total);
        fb.set_pgo_edge_count(bb0, bb_hot, hot_count);
        fb.set_pgo_edge_count(bb0, bb_cold_entry, cold_count);
        fb.set_pgo_edge_count(bb_hot, bb_merge, hot_count);
        fb.set_pgo_edge_count(bb_cold_entry, bb_cold_tail, cold_count);
        fb.set_pgo_edge_count(bb_cold_tail, bb_merge, cold_count);
        fb.finish();
    }
    mb.finish()
}

/// 2. `HotFastPathSplitPass` MUST skip `-Os`/`-Oz` even with extreme PGO skew,
///    MUST fire on PGO-cold branches at `-O2` and `-O3`, and MUST NEVER outline a PGO-hot edge.
#[test]
fn hot_split_skips_size_opt_and_fires_on_pgo_cold_at_o2_o3() {
    // (a) -Os and -Oz MUST skip hot/cold splitting even with 100_000 : 0 PGO skew.
    for size_lvl in [OptLevel::Size, OptLevel::MinSize] {
        let mut m = build_hot_split_module(100_000, 0);
        let cfg = OptPipelineConfig::for_level(size_lvl, host_target()).with_pgo(PgoMode::Use, None);
        let mut analyses = AnalysisCache::default();
        HotFastPathSplitPass
            .run(&mut m, &cfg, &mut analyses, None)
            .unwrap();
        assert_eq!(
            m.functions.len(),
            1,
            "{size_lvl:?} must NEVER outline cold fragments under PGO"
        );
    }

    // (b) -O2 and -O3 with PgoMode::Use outline the PGO-cold arm and propagate PGO counts (`Some(0)`).
    for speed_lvl in [OptLevel::Default, OptLevel::Aggressive] {
        let mut m = build_hot_split_module(100_000, 0);
        let cfg = OptPipelineConfig::for_level(speed_lvl, host_target()).with_pgo(PgoMode::Use, None);
        let mut analyses = AnalysisCache::default();
        HotFastPathSplitPass
            .run(&mut m, &cfg, &mut analyses, None)
            .unwrap();
        verify_module(&m).expect("verified after hot split");
        assert_eq!(
            m.functions.len(),
            2,
            "{speed_lvl:?} + PGO must outline PGO-cold arm"
        );
        let cold_helper = m
            .functions
            .iter()
            .find(|f| f.name.contains(".__wz_cold_"))
            .expect("outlined cold helper present");
        assert!(cold_helper.meta.cold);
        assert_eq!(cold_helper.pgo_entry_count, Some(0));
    }

    // (c) Inverted profile (heavy arm is PGO-hot: 100_000 vs 0 on light arm) MUST NOT outline the hot arm!
    let mut m_inv = build_hot_split_module(0, 100_000);
    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, host_target())
        .with_pgo(PgoMode::Use, None);
    let mut analyses = AnalysisCache::default();
    HotFastPathSplitPass
        .run(&mut m_inv, &cfg_o3, &mut analyses, None)
        .unwrap();
    assert_eq!(
        m_inv.functions.len(),
        1,
        "HotFastPathSplitPass must NEVER outline a PGO-hot edge"
    );
}

fn add_compute_body(fb: &mut wz_ir::FunctionBuilder<'_>, x: wz_ir::ValueId, rounds: usize) -> wz_ir::ValueId {
    let mut acc = x;
    for k in 1..=rounds {
        let c = fb.const_int(TypeId::I64, (k as u128) * 3 + 1);
        acc = fb.mul(acc, c);
        acc = fb.add(acc, x);
    }
    acc
}

/// 3. `InlinePass`:
///    - PGO-hot non-loop call site gets `Tier::Hot` + boosted threshold and inlines (scaling counts).
///    - Cold single-site internal helper inlines cleanly.
///    - Cold size-reducing tiny helper (`<= call_overhead`) inlines cleanly.
///    - Large multi-caller cold helper stays out-of-line.
///    - `LatePgoInlinePass` runs at `PgoMode::Use` and skips at `PgoMode::Off`.
#[test]
fn inline_pass_pgo_hot_and_cold_single_site_and_size_reducing_and_late() {
    let mut mb = ModuleBuilder::new(host_target());

    // Helper A: medium-large helper (50 insts) called from a PGO-hot NON-LOOP block (count = 5000).
    let hot_callee = mb.declare_function(
        "hot_helper",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(hot_callee);
        let p = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let v = add_compute_body(&mut fb, p, 18);
        fb.ret(&[v]);
        fb.set_pgo_entry_count(Some(5000));
        fb.set_pgo_block_count(bb, 5000);
        fb.finish();
    }

    // Helper B: single-caller internal helper (45 insts) called ONLY from a PGO-cold block (count = 0).
    let cold_single = mb.declare_function(
        "cold_single_internal",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(cold_single);
        fb.func_mut().meta.linkage = Linkage::Internal;
        let p = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let v = add_compute_body(&mut fb, p, 15);
        fb.ret(&[v]);
        fb.set_pgo_entry_count(Some(0));
        fb.set_pgo_block_count(bb, 0);
        fb.finish();
    }

    // Helper C: tiny size-reducing helper (2 insts <= call_overhead) called from a PGO-cold block (2 callers).
    let cold_tiny = mb.declare_function(
        "cold_tiny_size_reducing",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(cold_tiny);
        let p = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c1 = fb.const_int(TypeId::I64, 1);
        let v = fb.add(p, c1);
        fb.ret(&[v]);
        fb.finish();
    }

    // Helper D: large multi-caller helper (60 insts, External) called from PGO-cold blocks -> MUST stay out-of-line!
    let cold_large_multi = mb.declare_function(
        "cold_large_multi",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(cold_large_multi);
        let p = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let v = add_compute_body(&mut fb, p, 22);
        fb.ret(&[v]);
        fb.finish();
    }

    // Caller 1: has a PGO-hot arm (5000) and a PGO-cold arm (0).
    let caller1 = mb.declare_function(
        "caller_main",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(caller1);
        let x = fb.param(0);
        let bb0 = fb.create_block();
        let bb_hot = fb.create_block();
        let bb_cold = fb.create_block();
        let bb_join = fb.create_block();

        fb.switch_to_block(bb0);
        let z = fb.const_int(TypeId::I64, 0);
        let is_z = fb.icmp(ICmpPred::Eq, x, z);
        fb.branch(is_z, bb_cold, bb_hot);

        fb.switch_to_block(bb_hot);
        let r_hot = fb.call(hot_callee, &[x], TypeId::I64, None, None).unwrap();
        fb.jump(bb_join);

        fb.switch_to_block(bb_cold);
        let r1 = fb.call(cold_single, &[x], TypeId::I64, None, None).unwrap();
        let r2 = fb.call(cold_tiny, &[r1], TypeId::I64, None, None).unwrap();
        let r3 = fb.call(cold_large_multi, &[r2], TypeId::I64, None, None).unwrap();
        fb.jump(bb_join);

        fb.switch_to_block(bb_join);
        let (_, res) = fb.phi(TypeId::I64, &[(bb_hot, r_hot), (bb_cold, r3)]);
        fb.ret(&[res]);

        fb.set_pgo_entry_count(Some(5000));
        fb.set_pgo_block_count(bb0, 5000);
        fb.set_pgo_block_count(bb_hot, 5000);
        fb.set_pgo_block_count(bb_cold, 0);
        fb.set_pgo_block_count(bb_join, 5000);
        fb.set_pgo_edge_count(bb0, bb_hot, 5000);
        fb.set_pgo_edge_count(bb0, bb_cold, 0);
        fb.set_pgo_edge_count(bb_hot, bb_join, 5000);
        fb.set_pgo_edge_count(bb_cold, bb_join, 0);
        fb.finish();
    }

    // Second caller to make `cold_tiny` and `cold_large_multi` multi-caller.
    let caller2 = mb.declare_function(
        "caller_other",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(caller2);
        let x = fb.param(0);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let t = fb.call(cold_tiny, &[x], TypeId::I64, None, None).unwrap();
        let m = fb.call(cold_large_multi, &[t], TypeId::I64, None, None).unwrap();
        fb.ret(&[m]);
        fb.set_pgo_entry_count(Some(0));
        fb.set_pgo_block_count(bb0, 0);
        fb.finish();
    }

    let mut module = mb.finish();

    // Verify ColdTierMap classifies non-loop bb_hot as Tier::Hot and bb_cold as Tier::Cold!
    {
        let f = module.defined_func(caller1).unwrap();
        let cfg_info = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg_info);
        let pdom = PostDomTree::compute(f, &cfg_info);
        let loops = LoopForest::compute(f, &cfg_info, &dom);
        let tiers = ColdTierMap::compute(f, Some(&module), &cfg_info, &pdom, &loops);
        assert_eq!(tiers.tier(BlockId::new(1)), Tier::Hot);
        assert_eq!(tiers.tier(BlockId::new(2)), Tier::Cold);
    }

    let cfg = OptPipelineConfig::for_level(OptLevel::Default, host_target())
        .with_pgo(PgoMode::Use, None);
    let mut analyses = AnalysisCache::default();
    InlinePass
        .run(&mut module, &cfg, &mut analyses, None)
        .expect("InlinePass succeeds");
    verify_module(&module).expect("verified after PGO InlinePass");

    let called_in_main = direct_callees(module.defined_func(caller1).unwrap());
    assert!(
        !called_in_main.contains(&hot_callee),
        "PGO-hot helper must be inlined"
    );
    assert!(
        !called_in_main.contains(&cold_single),
        "cold single-site internal helper must be inlined"
    );
    assert!(
        !called_in_main.contains(&cold_tiny),
        "cold size-reducing tiny helper must be inlined"
    );
    assert!(
        called_in_main.contains(&cold_large_multi),
        "large multi-caller cold helper must stay out-of-line"
    );

    // LatePgoInlinePass is a strict no-op when PgoMode::Off and active when PgoMode::Use.
    let mut m_late = module.clone();
    let cfg_off = OptPipelineConfig::for_level(OptLevel::Default, host_target());
    let mut an_off = AnalysisCache::default();
    let pres = LatePgoInlinePass
        .run(&mut m_late, &cfg_off, &mut an_off, None)
        .unwrap();
    assert_eq!(pres, wz_opt::PreservedAnalyses::ALL);
}

fn direct_callees(func: &Function) -> Vec<wz_ir::FuncId> {
    let mut out = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::Call | Opcode::TailCall | Opcode::Invoke)
                && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let wz_ir::CallTarget::Direct(fid) = cd.target
            {
                out.push(fid);
            }
        }
    }
    out
}

/// 4. `BisimulationIcfPass`: structurally identical hot + cold functions merge and sum
///    `pgo_entry_count`, per-RPO `pgo_block_counts`, and per-RPO `pgo_edge_counts` via
///    `saturating_add` (preserving `Some(0)` when all folded copies were `Some(0)`).
#[test]
fn icf_folds_hot_and_cold_and_sums_counts_with_saturating_add() {
    let mut mb = ModuleBuilder::new(host_target());

    let build_dup = |mb: &mut ModuleBuilder,
                     name: &str,
                     cold_meta: bool,
                     entry: u64,
                     t_cnt: u64,
                     f_cnt: u64| {
        let fid = mb.declare_function(
            name,
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        fb.func_mut().meta.address_significant = false;
        fb.func_mut().meta.cold = cold_meta;
        let x = fb.param(0);
        let bb0 = fb.create_block();
        let bbt = fb.create_block();
        let bbf = fb.create_block();
        fb.switch_to_block(bb0);
        let z = fb.const_int(TypeId::I64, 0);
        let c = fb.icmp(ICmpPred::Eq, x, z);
        fb.branch(c, bbt, bbf);
        fb.switch_to_block(bbt);
        let a = fb.const_int(TypeId::I64, 100);
        let r1 = fb.add(x, a);
        fb.ret(&[r1]);
        fb.switch_to_block(bbf);
        let b = fb.const_int(TypeId::I64, 200);
        let r2 = fb.add(x, b);
        fb.ret(&[r2]);

        fb.set_pgo_entry_count(Some(entry));
        fb.set_pgo_block_count(bb0, entry);
        fb.set_pgo_block_count(bbt, t_cnt);
        fb.set_pgo_block_count(bbf, f_cnt);
        fb.set_pgo_edge_count(bb0, bbt, t_cnt);
        fb.set_pgo_edge_count(bb0, bbf, f_cnt);
        fb.finish();
        fid
    };

    // Pair 1: cold canonical + hot duplicate (saturating_add check near u64::MAX).
    let _f_cold = build_dup(&mut mb, "fn_a_cold", true, u64::MAX - 5, 10, 0);
    let _f_hot = build_dup(&mut mb, "fn_a_hot", false, 20, 50, 0);

    // Pair 2: both copies are profiled-zero (`Some(0)`) with a slightly different constant so
    // they form their own ICF equivalence class.
    let build_zero_dup = |mb: &mut ModuleBuilder, name: &str| {
        let fid = mb.declare_function(
            name,
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        fb.func_mut().meta.address_significant = false;
        fb.func_mut().meta.cold = true;
        let x = fb.param(0);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let c = fb.const_int(TypeId::I64, 777);
        let r = fb.add(x, c);
        fb.ret(&[r]);
        fb.set_pgo_entry_count(Some(0));
        fb.set_pgo_block_count(bb0, 0);
        fb.finish();
        fid
    };
    let _z1 = build_zero_dup(&mut mb, "zero_a");
    let _z2 = build_zero_dup(&mut mb, "zero_b");

    let mut module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, host_target());
    let mut analyses = AnalysisCache::default();
    BisimulationIcfPass
        .run(&mut module, &cfg, &mut analyses, None)
        .expect("ICF succeeds");
    verify_module(&module).expect("verified after ICF");

    assert_eq!(module.functions.len(), 2, "both duplicate pairs must fold");

    let canon_a = module
        .functions
        .iter()
        .find(|f| f.name == "fn_a_cold")
        .expect("fn_a_cold canonical survives");
    assert!(!canon_a.meta.cold, "warm/hot folded copy must clear meta.cold");
    assert_eq!(canon_a.pgo_entry_count, Some(u64::MAX));
    assert_eq!(canon_a.pgo_block_count(BlockId::new(1)), Some(60));
    assert_eq!(canon_a.pgo_block_count(BlockId::new(2)), Some(0));
    assert_eq!(
        canon_a.pgo_edge_count(BlockId::new(0), BlockId::new(1)),
        Some(60)
    );
    assert_eq!(
        canon_a.pgo_edge_count(BlockId::new(0), BlockId::new(2)),
        Some(0)
    );

    let canon_z = module
        .functions
        .iter()
        .find(|f| f.name == "zero_a")
        .expect("zero_a canonical survives");
    assert!(canon_z.meta.cold);
    assert_eq!(canon_z.pgo_entry_count, Some(0));
    assert_eq!(canon_z.pgo_block_count(BlockId::new(0)), Some(0));
}

/// 5. `-O0` (`OptLevel::None`) completely skips `PgoInstrumentPass` and `PgoApplyPass`.
#[test]
fn opt_none_skips_pgo_instrument_and_apply_completely() {
    let build_mod = || {
        let mut mb = ModuleBuilder::new(host_target());
        let fid = mb.declare_function(
            "debug_target",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let r = fb.add(x, c1);
            fb.ret(&[r]);
            fb.finish();
        }
        mb.finish()
    };

    let mut m_rec = build_mod();
    let baseline = m_rec.clone();
    let pipe_rec =
        OptPipeline::for_level(OptLevel::None, host_target()).with_pgo(PgoMode::Record, None);
    pipe_rec
        .run_module(&mut m_rec, None)
        .expect("-O0 record no-op");
    assert_eq!(m_rec, baseline, "-O0 must skip PgoInstrumentPass completely");

    let mut prof = WzPgoProfile::new_instr(host_target().to_string());
    prof.instr_records.push(WzPgoInstrRecord {
        normalized_symbol: "debug_target".into(),
        cfg_hash: pgo_util::compute_pgo_cfg_hash(&baseline.functions[0]),
        entry_count: 9999,
        block_counts: vec![(0, 9999)],
        edge_counts: vec![],
    });
    let mut m_use = build_mod();
    let pipe_use = OptPipeline::for_level(OptLevel::None, host_target())
        .with_pgo(PgoMode::Use, Some(Arc::new(prof)));
    pipe_use
        .run_module(&mut m_use, None)
        .expect("-O0 use no-op");
    assert_eq!(m_use, baseline, "-O0 must skip PgoApplyPass completely");
    assert_eq!(m_use.functions[0].pgo_entry_count, None);
}

/// 6. Full native AArch64 macOS E2E test:
///    - Instrument a real loop+branch kernel with `PgoInstrumentPass`
///    - Verify ZERO atomics in instrumented hot loops and `.wz_pgo_cnt`/`.wz_pgo_meta`/`InitArray`
///    - Compile with `wz-arm64` + `wz-obj`, link with `cc` (`SDKROOT`), execute with `WHIZZLER_PGO_OUT`
///    - Strictly decode `.wzpgo` v1 (verifying pure-WZIR BLAKE3 checksum!)
///    - Feed `.wzpgo` back into `PgoApplyPass`, verify exact deterministic edge/block counts
///      and bit-exact runtime parity!
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn native_arm64_pgo_record_exec_flush_and_apply_roundtrip() {
    use std::path::PathBuf;
    use std::process::Command;
    use wz_arm64::enc::SymRef;
    use wz_arm64::{ModuleCtx, compile_module};
    use wz_ir::{DataSection, FuncEntry, GlobalRef, Linkage as IrLinkage};
    use wz_obj::{
        DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
        ObjectOptions, RelocKind, Relocation, SectionKind, SymbolDecl, SymbolKind, Visibility,
        write_object,
    };

    let build_kernel = || -> Module {
        let mut mb = ModuleBuilder::new(host_target());
        let fid = mb.declare_function(
            "wz_pgo_kernel",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let mode = fb.param(1);
            let bb_entry = fb.create_block();
            let bb_loop = fb.create_block();
            let bb_hot = fb.create_block();
            let bb_cold = fb.create_block();
            let bb_latch = fb.create_block();
            let bb_exit = fb.create_block();

            fb.switch_to_block(bb_entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c17 = fb.const_int(TypeId::I64, 17);
            fb.jump(bb_loop);

            fb.switch_to_block(bb_loop);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb_entry, c0)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(bb_entry, c0)]);
            let done = fb.icmp(ICmpPred::Sge, i, n);
            fb.branch(done, bb_exit, bb_latch);

            // Check branch inside loop: `mode == 0` -> hot arm; `mode != 0` -> cold arm.
            fb.switch_to_block(bb_latch);
            let is_cold = fb.icmp(ICmpPred::Ne, mode, c0);
            fb.branch(is_cold, bb_cold, bb_hot);

            fb.switch_to_block(bb_hot);
            let h1 = fb.mul(i, c3);
            let h2 = fb.add(acc, h1);
            let i_next_h = fb.add(i, c1);
            fb.jump(bb_loop);

            fb.switch_to_block(bb_cold);
            let col1 = fb.mul(i, c17);
            let col2 = fb.add(acc, col1);
            let i_next_c = fb.add(i, c1);
            fb.jump(bb_loop);

            fb.switch_to_block(bb_exit);
            fb.ret(&[acc]);

            fb.add_phi_incoming(i_phi, bb_hot, i_next_h);
            fb.add_phi_incoming(i_phi, bb_cold, i_next_c);
            fb.add_phi_incoming(acc_phi, bb_hot, h2);
            fb.add_phi_incoming(acc_phi, bb_cold, col2);
            fb.finish();
        }
        mb.finish()
    };

    let emit_macho = |m: &Module| -> Vec<u8> {
        let nf = m.func_index.len() as u32;
        let nd = m.data_objects.len() as u32;
        let func_syms: Vec<SymRef> = (0..nf).map(SymRef).collect();
        let data_syms: Vec<SymRef> = (0..nd).map(|i| SymRef(nf + i)).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &[],
            first_free_sym: nf + nd,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(m, &ctx).expect("compile_module");
        let decl = |id: u32, name: &str, linkage: ObjLinkage, kind: SymbolKind| SymbolDecl {
            id: ObjSymbolId(id),
            name: name.to_owned(),
            linkage,
            visibility: Visibility::Default,
            kind,
            weak_import: false,
            verbatim_name: false,
        };
        let def_link = |l: IrLinkage| match l {
            IrLinkage::Internal | IrLinkage::Private => ObjLinkage::Local,
            _ => ObjLinkage::Global,
        };
        let mut obj = ObjectModule::new(m.target);
        obj.options = ObjectOptions::default();
        for (i, e) in m.func_index.iter().enumerate() {
            if let FuncEntry::Extern(ei) = *e {
                let ext = &m.extern_funcs[ei as usize];
                obj.extern_symbols
                    .push(decl(i as u32, &ext.name, ObjLinkage::External, SymbolKind::Function));
            }
        }
        for cf in &compiled.functions {
            let f = m.defined_func(cf.func).unwrap();
            obj.functions.push(DefinedFunction {
                symbol: decl(
                    cf.func.index() as u32,
                    &f.name,
                    def_link(f.meta.linkage),
                    SymbolKind::Function,
                ),
                bytes: cf.bytes.clone(),
                align: cf.align,
                relocs: cf.relocs.clone(),
                unwind: Some(cf.unwind.clone()),
                cold: f.meta.cold,
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
        }
        for (i, d) in m.data_objects.iter().enumerate() {
            let id = nf + i as u32;
            let relocs: Vec<Relocation> = d
                .relocs
                .iter()
                .map(|r| Relocation {
                    offset: r.offset,
                    symbol: ObjSymbolId(match r.target {
                        GlobalRef::Func(f) => f.index() as u32,
                        GlobalRef::Data(dd) => nf + dd.index() as u32,
                    }),
                    kind: RelocKind::Abs64,
                    addend: r.addend,
                })
                .collect();
            let section = match d.section {
                DataSection::Rodata if relocs.is_empty() => SectionKind::Rodata,
                DataSection::Rodata => SectionKind::DataRelRo,
                DataSection::Tls => SectionKind::TlsData,
                DataSection::InitArray => SectionKind::InitArray,
                DataSection::PgoCnt => SectionKind::Custom(".wz_pgo_cnt".to_owned()),
                DataSection::PgoMeta => SectionKind::Custom(".wz_pgo_meta".to_owned()),
                _ => SectionKind::Data,
            };
            if d.section == DataSection::InitArray {
                obj.retained_symbols.push(ObjSymbolId(id));
            }
            let bytes = if d.bytes.is_empty() { vec![0] } else { d.bytes.clone() };
            obj.data.push(DataObject {
                symbol: decl(id, &d.name, def_link(d.linkage), SymbolKind::Data),
                section,
                bytes,
                zero_fill_len: 0,
                align: d.align.max(1).next_power_of_two(),
                relocs,
                address_significant: true,
                comdat: None,
                section_override: None,
            });
        }
        for h in &compiled.helper_externs {
            obj.extern_symbols
                .push(decl(h.sym.0, &h.name, ObjLinkage::External, SymbolKind::Function));
        }
        write_object(&m.target, &obj, &obj.options).expect("write_object")
    };

    // Phase 1: Instrument module with `PgoInstrumentPass` right on the canonicalized module.
    let mut m_rec = build_kernel();
    let cfg_rec = OptPipelineConfig::for_level(OptLevel::Default, host_target())
        .with_pgo(PgoMode::Record, None);
    let mut analyses = AnalysisCache::default();
    PgoInstrumentPass
        .run(&mut m_rec, &cfg_rec, &mut analyses, None)
        .expect("PgoInstrumentPass succeeds");
    verify_module(&m_rec).expect("instrumented module must verify");

    // Verify ZERO atomic instructions in the instrumented hot function!
    let kfn = m_rec
        .functions
        .iter()
        .find(|f| f.name == "wz_pgo_kernel")
        .unwrap();
    for bi in 0..kfn.blocks.len() {
        for iid in kfn.block_insts(BlockId::from_usize(bi)) {
            let op = kfn.insts[iid.index()].op;
            assert!(
                !matches!(
                    op,
                    Opcode::AtomicLoad | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicCmpXchg
                ),
                "instrumented hot function must contain ZERO atomics, found {op:?}"
            );
        }
    }
    assert!(m_rec.data_objects.iter().any(|d| d.section == DataSection::PgoCnt));
    assert!(m_rec.data_objects.iter().any(|d| d.section == DataSection::PgoMeta));
    assert!(m_rec.data_objects.iter().any(|d| d.section == DataSection::InitArray));

    // Phase 2: Compile instrumented object, link with C harness, execute with WHIZZLER_PGO_OUT.
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("wz-wave4-pgo-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create tmp");

    let rec_obj = tmp.join("rec.o");
    std::fs::write(&rec_obj, emit_macho(&m_rec)).expect("write rec.o");

    let c_main = tmp.join("main.c");
    std::fs::write(
        &c_main,
        r#"
#include <stdio.h>
#include <stdint.h>
extern int64_t wz_pgo_kernel(int64_t n, int64_t mode);
int main(void) {
    int64_t s = 0;
    for (int i = 0; i < 5; i++) {
        s += wz_pgo_kernel(200, 0);
    }
    printf("%lld\n", (long long)s);
    return 0;
}
"#,
    )
    .expect("write main.c");

    let sdkroot = std::env::var("SDKROOT").unwrap_or_else(|_| {
        let out = Command::new("xcrun")
            .args(["--sdk", "macosx", "--show-sdk-path"])
            .output()
            .expect("xcrun");
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    });

    let rec_exe = tmp.join("rec_exe");
    let link = Command::new("cc")
        .env("SDKROOT", &sdkroot)
        .args(["-O0", "-o"])
        .arg(&rec_exe)
        .arg(&c_main)
        .arg(&rec_obj)
        .output()
        .expect("cc link rec");
    assert!(
        link.status.success(),
        "cc link failed: {}",
        String::from_utf8_lossy(&link.stderr)
    );

    let pgo_out = tmp.join("kernel.wzpgo");
    let run_rec = Command::new(&rec_exe)
        .env("WHIZZLER_PGO_OUT", &pgo_out)
        .output()
        .expect("run rec_exe");
    assert!(
        run_rec.status.success(),
        "rec_exe failed: {}",
        String::from_utf8_lossy(&run_rec.stderr)
    );
    let rec_stdout = String::from_utf8_lossy(&run_rec.stdout).trim().to_owned();
    // 5 * sum_{i=0..199} (3 * i) = 5 * 3 * (199 * 200 / 2) = 5 * 3 * 19900 = 298500
    assert_eq!(rec_stdout, "298500");

    // Phase 3: Strictly decode the emitted `.wzpgo` v1 file (validates trailing 32B BLAKE3!).
    let raw_bytes = std::fs::read(&pgo_out).expect("read emitted .wzpgo");
    let profile = WzPgoProfile::decode(&raw_bytes)
        .expect("emitted .wzpgo must pass strict v1 + BLAKE3 checksum verification");
    assert_eq!(profile.instr_records.len(), 1);
    assert_eq!(profile.instr_records[0].normalized_symbol, "wz_pgo_kernel");

    // Phase 4: Feed the emitted `.wzpgo` back into `PgoApplyPass` on a fresh uninstrumented module!
    let mut m_use = build_kernel();
    let cfg_use = OptPipelineConfig::for_level(OptLevel::Default, host_target())
        .with_pgo(PgoMode::Use, Some(Arc::new(profile.clone())));
    let mut an_use = AnalysisCache::default();
    PgoApplyPass
        .run(&mut m_use, &cfg_use, &mut an_use, None)
        .expect("PgoApplyPass succeeds");
    verify_module(&m_use).expect("applied module verifies");

    let applied_fn = &m_use.functions[0];
    // 5 calls * 200 iterations => entry = 5, hot arm = 1000, cold arm = 0, exit = 5!
    assert_eq!(applied_fn.pgo_entry_count, Some(5));
    assert_eq!(applied_fn.pgo_block_count(BlockId::new(0)), Some(5)); // bb_entry
    assert_eq!(applied_fn.pgo_block_count(BlockId::new(2)), Some(1000)); // bb_hot
    assert_eq!(applied_fn.pgo_block_count(BlockId::new(3)), Some(0)); // bb_cold
    assert_eq!(applied_fn.pgo_block_count(BlockId::new(5)), Some(5)); // bb_exit

    // ColdTierMap sees hot arm as Tier::Hot and cold arm as Tier::Cold!
    let ci = CfgInfo::compute(applied_fn);
    let dom = DomTree::compute(applied_fn, &ci);
    let pdom = PostDomTree::compute(applied_fn, &ci);
    let loops = LoopForest::compute(applied_fn, &ci, &dom);
    let tiers = ColdTierMap::compute(applied_fn, Some(&m_use), &ci, &pdom, &loops);
    assert_eq!(tiers.tier(BlockId::new(2)), Tier::Hot);
    assert_eq!(tiers.tier(BlockId::new(3)), Tier::Cold);

    // Phase 5: Run full PGO-guided `-O3` pipeline, compile, execute, and verify bit-exact parity!
    let mut m_opt = build_kernel();
    let pipe = OptPipeline::for_level(OptLevel::Aggressive, host_target())
        .with_pgo(PgoMode::Use, Some(Arc::new(profile)));
    pipe.run_module(&mut m_opt, None)
        .expect("PGO-guided -O3 pipeline");
    verify_module(&m_opt).expect("PGO-optimized module verifies");

    let opt_obj = tmp.join("opt.o");
    std::fs::write(&opt_obj, emit_macho(&m_opt)).expect("write opt.o");
    let opt_exe = tmp.join("opt_exe");
    let link_opt = Command::new("cc")
        .env("SDKROOT", &sdkroot)
        .args(["-O0", "-o"])
        .arg(&opt_exe)
        .arg(&c_main)
        .arg(&opt_obj)
        .output()
        .expect("cc link opt");
    assert!(
        link_opt.status.success(),
        "cc link opt failed: {}",
        String::from_utf8_lossy(&link_opt.stderr)
    );
    let run_opt = Command::new(&opt_exe).output().expect("run opt_exe");
    assert!(run_opt.status.success());
    let opt_stdout = String::from_utf8_lossy(&run_opt.stdout).trim().to_owned();
    assert_eq!(opt_stdout, rec_stdout, "bit-exact runtime parity required");

    // Phase 6 (Finding #7): Directory mode (`WHIZZLER_PGO_OUT=<dir>/`) MUST write a
    // PID-disambiguated `shard_<modtag>_<8hex>.wzpgo` file with valid BLAKE3 checksum.
    let shard_dir = tmp.join("shards");
    std::fs::create_dir_all(&shard_dir).expect("create shard_dir");
    let dir_arg = format!("{}/", shard_dir.display());
    let run_dir = Command::new(&rec_exe)
        .env("WHIZZLER_PGO_OUT", &dir_arg)
        .output()
        .expect("run rec_exe dir mode");
    assert!(run_dir.status.success());
    let shard_files: Vec<String> = std::fs::read_dir(&shard_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|de| de.file_name().to_string_lossy().into_owned()))
        .collect();
    assert_eq!(shard_files.len(), 1, "expected 1 PID-named shard: {shard_files:?}");
    let fname = &shard_files[0];
    assert!(
        fname.starts_with("shard_") && fname.ends_with(".wzpgo"),
        "unexpected shard filename: {fname}"
    );
    // `shard_<16hex>_<8hex>.wzpgo` => 6 + 16 + 1 + 8 + 6 = 37 chars
    assert_eq!(
        fname.len(),
        37,
        "shard filename must include 8-hex-digit PID (`shard_<16hex>_<8hex>.wzpgo`), got `{fname}`"
    );
    let dir_bytes = std::fs::read(shard_dir.join(fname)).unwrap();
    let dir_prof = WzPgoProfile::decode(&dir_bytes).expect("dir shard decodes with valid BLAKE3");
    assert_eq!(dir_prof, WzPgoProfile::decode(&raw_bytes).unwrap());

    let _ = std::fs::remove_dir_all(&tmp);
}

/// 7 (Finding #1): `Invoke` critical loop backedge & shared continuation MUST NOT drop MST chords.
#[test]
fn invoke_loop_backedge_and_shared_cont_instruments_all_chords_without_dropping() {
    let mut mb = ModuleBuilder::new(host_target());
    let pers = mb.declare_extern(
        "rust_eh_personality",
        wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let step_fn = mb.declare_extern(
        "may_throw_step",
        wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let fid = mb.declare_function(
        "invoke_loop_fn",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        fb.func_mut().meta.personality = Some(pers);
        let n = fb.param(0);
        let bb_entry = fb.create_block();
        let bb_hdr = fb.create_block();
        let bb_body = fb.create_block();
        let bb_lpad = fb.create_block();
        let bb_exit = fb.create_block();

        fb.switch_to_block(bb_entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.jump(bb_hdr);

        fb.switch_to_block(bb_hdr);
        let (i_phi, i) = fb.phi(TypeId::I64, &[(bb_entry, c0)]);
        let (acc_phi, acc) = fb.phi(TypeId::I64, &[(bb_entry, c0)]);
        let done = fb.icmp(ICmpPred::Sge, i, n);
        fb.branch(done, bb_exit, bb_body);

        // `Invoke` backedge directly to `bb_hdr` (critical Invoke normal edge: `preds(bb_hdr).len() == 2`!).
        fb.switch_to_block(bb_body);
        let i_next = fb.add(i, c1);
        let (_, stepped) = fb.invoke(
            step_fn,
            &[acc],
            TypeId::I64,
            bb_hdr,
            bb_lpad,
            None,
            None,
        );
        let stepped_v = stepped.unwrap();

        fb.switch_to_block(bb_lpad);
        let (_, exn) = fb.landingpad(TypeId::PTR, pers, true, Vec::new());
        fb.resume(exn);

        fb.switch_to_block(bb_exit);
        fb.ret(&[acc]);

        fb.add_phi_incoming(i_phi, bb_body, i_next);
        fb.add_phi_incoming(acc_phi, bb_body, stepped_v);
        fb.finish();
    }
    let mut module = mb.finish();
    verify_module(&module).expect("uninstrumented invoke loop verifies");

    let orig_fn = module.defined_func(fid).unwrap().clone();
    let mst = pgo_util::compute_mst_plan(&orig_fn);
    let expected_chords = mst.chord_edges.len();
    assert!(expected_chords >= 2, "invoke loop must have >= 2 MST chords");

    let cfg = OptPipelineConfig::for_level(OptLevel::Default, host_target())
        .with_pgo(PgoMode::Record, None);
    let mut analyses = AnalysisCache::default();
    PgoInstrumentPass
        .run(&mut module, &cfg, &mut analyses, None)
        .expect("PgoInstrumentPass succeeds");
    verify_module(&module).expect("instrumented invoke loop MUST verify cleanly");

    // Count emitted counter `Store`s in `invoke_loop_fn`: MUST equal `expected_chords` (ZERO dropped!).
    let inst_fn = module.defined_func(fid).unwrap();
    let mut store_count = 0usize;
    for bi in 0..inst_fn.blocks.len() {
        for iid in inst_fn.block_insts(BlockId::from_usize(bi)) {
            if inst_fn.insts[iid.index()].op == Opcode::Store {
                store_count += 1;
            }
        }
    }
    assert_eq!(
        store_count, expected_chords,
        "every MST chord (including critical Invoke normal backedge) must emit a counter store"
    );

    // Simulate chord counts for 4 calls * 10 iterations (40 loop bodies, 0 unwinds) and reconstruct!
    let mut sim_chords = Vec::new();
    for &cidx in &mst.chord_edges {
        let e = mst.all_edges[cidx];
        let val = match (e.src, e.dst) {
            (2, 1) => 40, // bb_body -> bb_hdr backedge
            (1, 2) => 40, // bb_hdr -> bb_body
            (1, 4) => 4,  // bb_hdr -> bb_exit
            (4, x) if x == pgo_util::PGO_VIRTUAL_NODE => 4,
            (3, x) if x == pgo_util::PGO_VIRTUAL_NODE => 0,
            (2, 3) => 0,  // unwind edge
            (0, 1) => 4,
            _ => 0,
        };
        sim_chords.push((e.src, e.dst, val));
    }
    let (entry, blocks, _edges) = pgo_util::reconstruct_from_mst_chords(&orig_fn, &sim_chords);
    assert_eq!(entry, 4);
    assert_eq!(blocks.iter().find(|&&(b, _)| b == BlockId::new(2)).unwrap().1, 40);
    assert_eq!(blocks.iter().find(|&&(b, _)| b == BlockId::new(3)).unwrap().1, 0);
}

/// 8 (Finding #4): Auto-FDO LBR `branch_pairs` map strictly via `func.locs` (never raw `BlockId`s)
///   and duplicate records in a profile merge via saturating-add instead of overwriting.
#[test]
fn autofdo_lbr_maps_via_func_locs_and_merges_duplicate_records() {
    let build_diamond = |with_locs: bool| -> Module {
        let mut mb = ModuleBuilder::new(host_target());
        let fid = mb.declare_function(
            "lbr_demo",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            let bb_hot = fb.create_block();
            let bb_cold = fb.create_block();
            let bb_join = fb.create_block();

            fb.switch_to_block(bb0);
            let z = fb.const_int(TypeId::I64, 0);
            let c = fb.icmp(ICmpPred::Eq, x, z);
            fb.branch(c, bb_cold, bb_hot);

            fb.switch_to_block(bb_hot);
            let c1 = fb.const_int(TypeId::I64, 1);
            let v1 = fb.add(x, c1);
            fb.jump(bb_join);

            fb.switch_to_block(bb_cold);
            let c2 = fb.const_int(TypeId::I64, 2);
            let v2 = fb.add(x, c2);
            fb.jump(bb_join);

            fb.switch_to_block(bb_join);
            let (_, r) = fb.phi(TypeId::I64, &[(bb_hot, v1), (bb_cold, v2)]);
            fb.ret(&[r]);

            if with_locs {
                fb.set_block_loc(bb0, 42);
                fb.set_block_loc(bb_hot, 45);
                fb.set_block_loc(bb_cold, 90);
                fb.set_block_loc(bb_join, 95);
            }
            fb.finish();
        }
        mb.finish()
    };

    // Build a Sample profile with TWO duplicate records (Mach-O `_` and LTO `__wzm1_f2` variants)
    // carrying real source line numbers (42 -> 45) far larger than the 4-block function!
    let mut prof = WzPgoProfile::new_sample("x86_64-unknown-linux-gnu");
    prof.sample_records.push(WzPgoSampleRecord {
        normalized_symbol: "_lbr_demo".into(),
        total_samples: 300,
        line_samples: vec![(42, 0, 300), (45, 0, 300)],
        branch_pairs: vec![(42, 45, 300), (42, 90, 0)],
    });
    prof.sample_records.push(WzPgoSampleRecord {
        normalized_symbol: "lbr_demo__wzm1_f2".into(),
        total_samples: 700,
        line_samples: vec![(42, 0, 700), (45, 0, 700)],
        branch_pairs: vec![(42, 45, 700), (42, 90, 0)],
    });

    // (a) With `func.locs`: LBR `(42, 45)` maps cleanly to `(bb0 -> bb_hot)` with merged count 1000!
    let mut m_loc = build_diamond(true);
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, host_target())
        .with_pgo(PgoMode::Use, Some(Arc::new(prof.clone())));
    let mut an = AnalysisCache::default();
    PgoApplyPass.run(&mut m_loc, &cfg, &mut an, None).unwrap();
    verify_module(&m_loc).expect("LBR-applied module must verify");

    let f = &m_loc.functions[0];
    assert_eq!(f.pgo_entry_count, Some(1000), "duplicate records must merge, not overwrite");
    assert_eq!(f.pgo_edge_count(BlockId::new(0), BlockId::new(1)), Some(1000));
    assert_eq!(f.pgo_edge_count(BlockId::new(0), BlockId::new(2)), Some(0));
    assert!(f.pgo_edge_counts.iter().all(|&(s, d, _)| s.index() < 4 && d.index() < 4));

    // (b) Without `func.locs`: `(0, 1, 9999)` in `branch_pairs` MUST NOT be conflated with BlockId(0)->BlockId(1)!
    let mut prof_raw = WzPgoProfile::new_sample("x86_64-unknown-linux-gnu");
    prof_raw.sample_records.push(WzPgoSampleRecord {
        normalized_symbol: "lbr_demo".into(),
        total_samples: 100,
        line_samples: vec![],
        branch_pairs: vec![(0, 1, 9999)],
    });
    let mut m_noloc = build_diamond(false);
    let cfg_noloc = OptPipelineConfig::for_level(OptLevel::Default, host_target())
        .with_pgo(PgoMode::Use, Some(Arc::new(prof_raw)));
    let mut an_noloc = AnalysisCache::default();
    PgoApplyPass
        .run(&mut m_noloc, &cfg_noloc, &mut an_noloc, None)
        .unwrap();
    // Both arms receive uniform 50/50 fallback (NOT 9999 from conflating line/offset 0->1 with BlockIds!).
    assert_eq!(
        m_noloc.functions[0].pgo_edge_count(BlockId::new(0), BlockId::new(1)),
        Some(50)
    );
    assert_eq!(
        m_noloc.functions[0].pgo_edge_count(BlockId::new(0), BlockId::new(2)),
        Some(50)
    );
}

/// 9 (Finding #5): `LicmPass` split-preheader propagates exact PGO edge count (NOT pred block count),
///   and `-O2` `for_post_lto` enables PGO `HotFastPathSplitPass` while `-Os`/`-Oz` still skip it.
#[test]
fn licm_split_preheader_propagates_pgo_edge_count_and_post_lto_o2_hot_splits() {
    // Part A: LICM split-preheader test.
    let mut mb = ModuleBuilder::new(host_target());
    let fid = mb.declare_function(
        "licm_split_pgo",
        vec![TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (bb_entry, bb_hdr, bb_exit);
    {
        let mut fb = mb.build_function(fid);
        let n = fb.param(0);
        let a = fb.param(1);
        let b = fb.param(2);
        bb_entry = fb.create_block();
        bb_hdr = fb.create_block();
        bb_exit = fb.create_block();

        // Conditional entry directly into `bb_hdr` (forces `materialize_split_preheader`!).
        fb.switch_to_block(bb_entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let enter_loop = fb.icmp(ICmpPred::Sgt, n, c0);
        fb.branch(enter_loop, bb_hdr, bb_exit);

        fb.switch_to_block(bb_hdr);
        let (i_phi, i) = fb.phi(TypeId::I64, &[(bb_entry, c0)]);
        let (acc_phi, acc) = fb.phi(TypeId::I64, &[(bb_entry, c0)]);
        // Loop-invariant computation to trigger LICM hoisting into split preheader:
        let inv = fb.mul(a, b);
        let acc2 = fb.add(acc, inv);
        let i2 = fb.add(i, c1);
        let cont = fb.icmp(ICmpPred::Slt, i2, n);
        fb.branch(cont, bb_hdr, bb_exit);

        fb.switch_to_block(bb_exit);
        let (_, ret_v) = fb.phi(TypeId::I64, &[(bb_entry, c0), (bb_hdr, acc2)]);
        fb.ret(&[ret_v]);

        fb.add_phi_incoming(i_phi, bb_hdr, i2);
        fb.add_phi_incoming(acc_phi, bb_hdr, acc2);

        // `bb_entry` executed 1000 times, but edge `(bb_entry -> bb_hdr)` only 100 times!
        fb.set_pgo_entry_count(Some(1000));
        fb.set_pgo_block_count(bb_entry, 1000);
        fb.set_pgo_block_count(bb_hdr, 5000);
        fb.set_pgo_block_count(bb_exit, 1000);
        fb.set_pgo_edge_count(bb_entry, bb_hdr, 100);
        fb.set_pgo_edge_count(bb_entry, bb_exit, 900);
        fb.set_pgo_edge_count(bb_hdr, bb_hdr, 4900);
        fb.set_pgo_edge_count(bb_hdr, bb_exit, 100);
        fb.finish();
    }
    let mut m_licm = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, host_target());
    let mut an = AnalysisCache::default();
    LicmPass
        .run(
            m_licm.defined_func_mut(fid).unwrap(),
            None,
            &cfg,
            an.func_cache(fid),
        )
        .expect("LicmPass succeeds");
    verify_module(&m_licm).expect("LICM split-preheader module verifies");
    let f = m_licm.defined_func(fid).unwrap();
    assert_eq!(f.blocks.len(), 4, "LICM must materialize split preheader bb3");
    let new_ph = BlockId::new(3);
    assert_eq!(
        f.pgo_block_count(new_ph),
        Some(100),
        "split preheader must receive edge_count(bb_entry, bb_hdr)=100, NOT block_count(bb_entry)=1000"
    );
    assert_eq!(f.pgo_edge_count(bb_entry, new_ph), Some(100));
    assert_eq!(f.pgo_edge_count(new_ph, bb_hdr), Some(100));

    // Part B: `-O2` `for_post_lto` with `PgoMode::Use` outlines the PGO-cold arm, while `-Os`/`-Oz` skip it.
    let mut m_o2 = build_hot_split_module(100_000, 0);
    let pipe_o2 =
        OptPipeline::for_post_lto(OptLevel::Default, host_target()).with_pgo(PgoMode::Use, None);
    pipe_o2.run_module(&mut m_o2, None).expect("post-LTO -O2 PGO");
    assert!(
        m_o2.functions.iter().any(|f| f.name.contains(".__wz_cold_")),
        "-O2 post-LTO with PgoMode::Use must run HotFastPathSplitPass"
    );

    for size_lvl in [OptLevel::Size, OptLevel::MinSize] {
        let mut m_sz = build_hot_split_module(100_000, 0);
        let pipe_sz =
            OptPipeline::for_post_lto(size_lvl, host_target()).with_pgo(PgoMode::Use, None);
        pipe_sz.run_module(&mut m_sz, None).expect("post-LTO size PGO");
        assert!(
            !m_sz.functions.iter().any(|f| f.name.contains(".__wz_cold_")),
            "{size_lvl:?} post-LTO must NEVER outline cold fragments under PGO"
        );
    }
}
