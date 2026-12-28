//! Mandatory bit-for-bit IR parity tests for `FuncFeatures` fast-reject guards.
//!
//! Runs the full `OptPipeline` across `OptLevel::{Less, Default, Aggressive, Size, MinSize}`
//! on >= 256 fuzzed modules, LTO pipelines, parallel multi-threaded batches, and targeted
//! single-pass edge cases with `enable_feature_fast_reject = true` vs `false`, asserting
//! 100% exact bit-for-bit equality of both `wz_ir::print_module` and `Module` equality.

use wz_ir::{
    FuzzGenConfig, ICmpPred, InstFlags, Module, ModuleBuilder, Opcode, RandomIrGenerator,
    Signature, TypeId, print_module, verify_module,
};
use wz_opt::{OptLevel, OptPipeline};
use wz_target::{CallingConv, CpuFeatures, TargetSpec, X86_64Features};

const ALL_LEVELS: [OptLevel; 5] = [
    OptLevel::Less,
    OptLevel::Default,
    OptLevel::Aggressive,
    OptLevel::Size,
    OptLevel::MinSize,
];

fn arm64_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

fn x86_baseline_target() -> TargetSpec {
    TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
}

fn x86_avx2_target() -> TargetSpec {
    let mut t = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut f = X86_64Features::baseline();
    f.avx = true;
    f.avx2 = true;
    f.xsave_xgetbv = true;
    t.features = CpuFeatures::X86_64(f);
    t
}

fn assert_pipeline_parity(
    base: &Module,
    target: TargetSpec,
    level: OptLevel,
    threads: usize,
    label: &str,
) {
    let mut m_fast = base.clone();
    let mut p_fast = OptPipeline::for_level(level, target).with_threads(threads);
    p_fast.config_mut().verify_each = false;
    p_fast.config_mut().enable_feature_fast_reject = true;
    p_fast
        .run_module(&mut m_fast, None)
        .unwrap_or_else(|e| panic!("{label} ({level:?}, threads={threads}) fast=true failed: {e}"));
    verify_module(&m_fast)
        .unwrap_or_else(|e| panic!("{label} ({level:?}, threads={threads}) fast=true verify: {e:?}"));

    let mut m_off = base.clone();
    let mut p_off = OptPipeline::for_level(level, target).with_threads(threads);
    p_off.config_mut().verify_each = false;
    p_off.config_mut().enable_feature_fast_reject = false;
    p_off
        .run_module(&mut m_off, None)
        .unwrap_or_else(|e| panic!("{label} ({level:?}, threads={threads}) fast=false failed: {e}"));
    verify_module(&m_off)
        .unwrap_or_else(|e| panic!("{label} ({level:?}, threads={threads}) fast=false verify: {e:?}"));

    let ir_fast = print_module(&m_fast);
    let ir_off = print_module(&m_off);
    assert_eq!(
        ir_fast, ir_off,
        "printed IR diverged on {label} ({level:?}, target={target:?}, threads={threads})"
    );
    assert_eq!(
        m_fast, m_off,
        "Module IR diverged structurally on {label} ({level:?}, target={target:?}, threads={threads})"
    );
}

#[test]
fn fuzz_512_modules_all_opt_levels_bit_identical() {
    let targets = [arm64_target(), x86_baseline_target(), x86_avx2_target()];
    for seed in 0u64..512 {
        let target = targets[(seed as usize) % targets.len()];
        let cfg = FuzzGenConfig {
            target,
            ops_per_block: match seed % 4 {
                0 => 2,
                1 => 6,
                2 => 10,
                _ => 16,
            },
            max_loop_iters: 4 + (seed % 5),
            enable_simd: (seed % 3) != 0,
            enable_float: (seed % 2) == 0,
            enable_memory: (seed % 5) != 0,
            enable_irreducible_cfg: (seed % 4) == 0,
        };
        let (base, _) = RandomIrGenerator::new(cfg).generate(0xA2_0000_0000 + seed);
        verify_module(&base).unwrap();
        let label = format!("fuzz_seed_{seed}");
        for level in ALL_LEVELS {
            assert_pipeline_parity(&base, target, level, 1, &label);
        }
    }
}

#[test]
fn pre_and_post_lto_pipelines_bit_identical() {
    let targets = [arm64_target(), x86_avx2_target()];
    for seed in 0u64..64 {
        let target = targets[(seed as usize) % targets.len()];
        let cfg = FuzzGenConfig {
            target,
            ops_per_block: 8,
            max_loop_iters: 5,
            enable_simd: true,
            enable_float: (seed % 2) == 0,
            enable_memory: true,
            enable_irreducible_cfg: (seed % 3) == 0,
        };
        let (base, _) = RandomIrGenerator::new(cfg).generate(0xB2_0000_0000 + seed);
        verify_module(&base).unwrap();

        for level in ALL_LEVELS {
            let run_lto = |fast: bool| -> Module {
                let mut m = base.clone();
                let mut pre = OptPipeline::for_pre_lto(level, target);
                pre.config_mut().verify_each = false;
                pre.config_mut().enable_feature_fast_reject = fast;
                pre.run_module(&mut m, None).unwrap();

                let mut early = OptPipeline::for_post_lto_early(level, target);
                early.config_mut().verify_each = false;
                early.config_mut().enable_feature_fast_reject = fast;
                early.run_module(&mut m, None).unwrap();

                let mut late = OptPipeline::for_post_lto_late(level, target);
                late.config_mut().verify_each = false;
                late.config_mut().enable_feature_fast_reject = fast;
                late.run_module(&mut m, None).unwrap();
                verify_module(&m).unwrap();
                m
            };

            let m_fast = run_lto(true);
            let m_off = run_lto(false);
            assert_eq!(
                print_module(&m_fast),
                print_module(&m_off),
                "pre/post-LTO IR diverged on seed={seed} ({level:?}, {target:?})"
            );
            assert_eq!(m_fast, m_off);
        }
    }
}

fn build_mixed_48_func_module(target: TargetSpec) -> Module {
    let mut mb = ModuleBuilder::new(target);
    let mut fids = Vec::with_capacity(48);
    for i in 0..48usize {
        let params = match i % 4 {
            0 => vec![TypeId::I64, TypeId::I64],
            1 => vec![TypeId::PTR, TypeId::I64],
            2 => vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            _ => vec![TypeId::I64],
        };
        let fid = mb.declare_function(
            format!("mixed_fn_{i}"),
            params,
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        fids.push(fid);
    }

    for (i, &fid) in fids.iter().enumerate() {
        let mut fb = mb.build_function(fid);
        match i % 4 {
            0 => {
                // Multi-block with stack slot, arithmetic, and optional call.
                let slot = fb.create_slot(8, 8);
                let entry = fb.create_block();
                let then_bb = fb.create_block();
                let else_bb = fb.create_block();
                let merge = fb.create_block();

                fb.switch_to_block(entry);
                let a = fb.param(0);
                let b = fb.param(1);
                let sp = fb.addr_of_slot(slot);
                fb.store(sp, a, 8);
                let mut acc = fb.load(sp, TypeId::I64, 8);
                for s in 0..32usize {
                    let c = fb.const_int(TypeId::I64, ((i * 7 + s * 3 + 1) & 0xff) as u128);
                    let t1 = fb.add(acc, c);
                    let t2 = fb.add(acc, c);
                    let _dead = fb.sub(t2, c);
                    acc = fb.binop(Opcode::Xor, InstFlags::NONE, t1, b);
                }
                let cmp = fb.icmp(ICmpPred::Slt, acc, b);
                fb.branch(cmp, then_bb, else_bb);

                fb.switch_to_block(then_bb);
                let v1 = fb.add(acc, b);
                fb.jump(merge);

                fb.switch_to_block(else_bb);
                let v2 = fb.sub(acc, b);
                fb.jump(merge);

                fb.switch_to_block(merge);
                let (_, out) = fb.phi(TypeId::I64, &[(then_bb, v1), (else_bb, v2)]);
                fb.ret(&[out]);
            }
            1 => {
                // Counted loop over memory buffer (exercises loop passes).
                let entry = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();
                let p = fb.param(0);
                let n = fb.param(1);

                fb.switch_to_block(entry);
                let zero = fb.const_int(TypeId::I64, 0);
                let one = fb.const_int(TypeId::I64, 1);
                let enter = fb.icmp(ICmpPred::Ult, zero, n);
                fb.branch(enter, hdr, exit);

                fb.switch_to_block(hdr);
                let (idx_phi, idx) = fb.phi(TypeId::I64, &[(entry, zero)]);
                let (sum_phi, sum) = fb.phi(TypeId::I64, &[(entry, zero)]);
                fb.jump(body);

                fb.switch_to_block(body);
                let ptr = fb.ptr_offset(p, idx);
                let b = fb.load(ptr, TypeId::I8, 1);
                let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                let next_sum = fb.add(sum, b64);
                let next_idx = fb.add(idx, one);
                let cont = fb.icmp(ICmpPred::Ult, next_idx, n);
                fb.add_phi_incoming(idx_phi, body, next_idx);
                fb.add_phi_incoming(sum_phi, body, next_sum);
                fb.branch(cont, hdr, exit);

                fb.switch_to_block(exit);
                let (_, res) = fb.phi(TypeId::I64, &[(entry, zero), (body, next_sum)]);
                fb.ret(&[res]);
            }
            2 => {
                // Straight-line narrow loads + byte stores (exercises load-join / buffer-batch / narrow-copies).
                let entry = fb.create_block();
                fb.switch_to_block(entry);
                let src = fb.param(0);
                let dst = fb.param(1);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I16, 8);
                let b0 = fb.load(src, TypeId::I8, 1);
                let src1 = fb.ptr_offset(src, c1);
                let b1 = fb.load(src1, TypeId::I8, 1);
                fb.store(dst, b0, 1);
                let dst1 = fb.ptr_offset(dst, c1);
                fb.store(dst1, b1, 1);
                let z0 = fb.cast(Opcode::ZExt, b0, TypeId::I16);
                let z1 = fb.cast(Opcode::ZExt, b1, TypeId::I16);
                let sh = fb.binop(Opcode::Shl, InstFlags::NONE, z1, c8);
                let joined = fb.binop(Opcode::Or, InstFlags::NONE, z0, sh);
                let out = fb.cast(Opcode::ZExt, joined, TypeId::I64);
                fb.ret(&[out]);
            }
            _ => {
                // Tiny single-block leaf identity function (exercises fast-reject across almost all passes).
                let entry = fb.create_block();
                fb.switch_to_block(entry);
                let x = fb.param(0);
                fb.ret(&[x]);
            }
        }
        fb.finish();
    }
    mb.finish()
}

#[test]
fn parallel_vs_sequential_and_fast_reject_bit_identical() {
    for target in [arm64_target(), x86_avx2_target()] {
        let base = build_mixed_48_func_module(target);
        let total_insts: usize = base.functions.iter().map(|f| f.insts.len()).sum();
        assert!(base.functions.len() >= 32 && total_insts >= 2048);

        for level in ALL_LEVELS {
            assert_pipeline_parity(&base, target, level, 1, "mixed_48");
            assert_pipeline_parity(&base, target, level, 4, "mixed_48");

            // Also verify 1-thread fast=true == 4-thread fast=true including PassStats.
            let mut m1 = base.clone();
            let mut p1 = OptPipeline::for_level(level, target).with_threads(1);
            p1.config_mut().verify_each = false;
            let s1 = p1.run_module(&mut m1, None).unwrap();

            let mut m4 = base.clone();
            let mut p4 = OptPipeline::for_level(level, target).with_threads(4);
            p4.config_mut().verify_each = false;
            let s4 = p4.run_module(&mut m4, None).unwrap();

            assert_eq!(s1, s4, "PassStats diverged 1 vs 4 threads ({level:?})");
            assert_eq!(print_module(&m1), print_module(&m4));
            assert_eq!(m1, m4);
        }
    }
}

#[test]
fn targeted_guarded_pass_edge_cases_bit_identical() {
    for target in [arm64_target(), x86_avx2_target()] {
        let mut mb = ModuleBuilder::new(target);

        // 1. Leaf single-block function with 2 non-volatile I8 stores (BufferAppendBatch Phase 2).
        let f_i8_stores = mb.declare_function(
            "single_block_i8_stores",
            vec![TypeId::PTR, TypeId::I8, TypeId::I8],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_i8_stores);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            let a = fb.param(1);
            let b = fb.param(2);
            let one = fb.const_int(TypeId::I64, 1);
            let p1 = fb.ptr_offset(p, one);
            fb.store(p, a, 1);
            fb.store(p1, b, 1);
            fb.ret(&[]);
            fb.finish();
        }

        // 2. High-GPR-pressure single-block function (SinkColdDefsPass GPR scheduler).
        let f_high_gpr = mb.declare_function(
            "single_block_high_gpr",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_high_gpr);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let y = fb.param(1);
            let mut vals = Vec::new();
            for k in 1u128..=24 {
                let c = fb.const_int(TypeId::I64, k * 7 + 3);
                vals.push(fb.add(x, c));
            }
            let mut acc = y;
            for v in vals {
                acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, v);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        // 3. Function with unreachable block and zero cold opcodes (MaterializeColdBlocksPass).
        let f_unreach_bb = mb.declare_function(
            "unreachable_block_no_cold_ops",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_unreach_bb);
            let entry = fb.create_block();
            let dead_bb = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            fb.ret(&[x]);
            fb.switch_to_block(dead_bb);
            fb.ret(&[x]);
            fb.finish();
        }

        // 4. Function with Branch(Or(ICmp, ICmp)) inside a loop (SwitchBitTestPass without Switch).
        let f_loop_or = mb.declare_function(
            "loop_byte_or_chain",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_loop_or);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let step = fb.create_block();
            let exit = fb.create_block();
            let p = fb.param(0);
            let n = fb.param(1);

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let c_sp = fb.const_int(TypeId::I8, b' ' as u128);
            let c_nl = fb.const_int(TypeId::I8, b'\n' as u128);
            let c_tb = fb.const_int(TypeId::I8, b'\t' as u128);
            let c_cr = fb.const_int(TypeId::I8, b'\r' as u128);
            let ok0 = fb.icmp(ICmpPred::Ult, zero, n);
            fb.branch(ok0, hdr, exit);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let ptr = fb.ptr_offset(p, i);
            let ch = fb.load(ptr, TypeId::I8, 1);
            let e1 = fb.icmp(ICmpPred::Eq, ch, c_sp);
            let e2 = fb.icmp(ICmpPred::Eq, ch, c_nl);
            let e3 = fb.icmp(ICmpPred::Eq, ch, c_tb);
            let e4 = fb.icmp(ICmpPred::Eq, ch, c_cr);
            let o1 = fb.binop(Opcode::Or, InstFlags::NONE, e1, e2);
            let o2 = fb.binop(Opcode::Or, InstFlags::NONE, e3, e4);
            let any = fb.binop(Opcode::Or, InstFlags::NONE, o1, o2);
            fb.branch(any, exit, step);

            fb.switch_to_block(step);
            let ni = fb.add(i, one);
            let cont = fb.icmp(ICmpPred::Ult, ni, n);
            fb.add_phi_incoming(i_phi, step, ni);
            fb.branch(cont, hdr, exit);

            fb.switch_to_block(exit);
            let (_, res) = fb.phi(TypeId::I64, &[(entry, zero), (hdr, i), (step, n)]);
            fb.ret(&[res]);
            fb.finish();
        }

        // 5. Function with 2 cold panic blocks ending in Unreachable (MergeColdPanicsPass).
        let panic_fn = mb.declare_extern(
            "core::panicking::panic",
            Signature::new(Vec::new(), Vec::new(), CallingConv::C),
        );
        let f_panics = mb.declare_function(
            "two_cold_panics",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_panics);
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let p1 = fb.create_block();
            let p2 = fb.create_block();
            let ok = fb.create_block();

            fb.switch_to_block(b0);
            let a = fb.param(0);
            let b = fb.param(1);
            let z = fb.const_int(TypeId::I64, 0);
            let c1 = fb.icmp(ICmpPred::Eq, a, z);
            fb.branch(c1, p1, b1);

            fb.switch_to_block(b1);
            let c2 = fb.icmp(ICmpPred::Eq, b, z);
            fb.branch(c2, p2, ok);

            fb.switch_to_block(p1);
            let _ = fb.call(panic_fn, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(p2);
            let _ = fb.call(panic_fn, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(ok);
            let s = fb.add(a, b);
            fb.ret(&[s]);
            fb.finish();
        }

        // 6. Pure leaf function with 0 slots and 2 overwritten stores (DSE local overwrite).
        let f_dse = mb.declare_function(
            "overwritten_stores_no_slots",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_dse);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            let a = fb.param(1);
            let b = fb.param(2);
            fb.store(p, a, 8);
            fb.store(p, b, 8);
            fb.ret(&[]);
            fb.finish();
        }

        // 7. Pure leaf function with 0 slots and 1 store + dead pure instruction (skip DSE, run ADCE).
        let f_adce = mb.declare_function(
            "single_store_with_dead_pure",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_adce);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            let a = fb.param(1);
            let c = fb.const_int(TypeId::I64, 99);
            let _dead = fb.add(a, c);
            fb.store(p, a, 8);
            fb.ret(&[]);
            fb.finish();
        }

        let base = mb.finish();
        verify_module(&base).unwrap();
        for level in ALL_LEVELS {
            assert_pipeline_parity(&base, target, level, 1, "targeted_edge_cases");
        }
    }
}

#[test]
fn materialize_cold_blocks_over_64_blocks_pgo_zero_entry_parity() {
    use wz_opt::OptPipelineConfig;
    use wz_opt::passes::{GvnPass, MaterializeColdBlocksPass};

    for target in [arm64_target(), x86_avx2_target()] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "pure_over_64_blocks_pgo_zero",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let stages = 34usize; // 1 + 34 * 2 = 69 reachable blocks (> 64)
            let entry = fb.create_block();
            let mut thens = Vec::with_capacity(stages);
            let mut merges = Vec::with_capacity(stages);
            for _ in 0..stages {
                thens.push(fb.create_block());
                merges.push(fb.create_block());
            }

            let ptr = fb.param(0);
            let mut acc = fb.param(1);
            let mut cur_bb = entry;
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);

            for k in 0..stages {
                let off = fb.const_int(TypeId::I64, (k as u128) * 8);
                let p_k = fb.ptr_offset(ptr, off);
                let val = fb.load(p_k, TypeId::I64, 8);
                let cond = fb.icmp(ICmpPred::Ne, val, zero);
                let then_bb = thens[k];
                let merge_bb = merges[k];
                fb.branch(cond, then_bb, merge_bb);

                fb.switch_to_block(then_bb);
                let next_val = fb.add(acc, val);
                fb.store(p_k, next_val, 8);
                fb.jump(merge_bb);

                fb.switch_to_block(merge_bb);
                let (_, merged) = fb.phi(TypeId::I64, &[(cur_bb, acc), (then_bb, next_val)]);
                acc = merged;
                cur_bb = merge_bb;
            }
            fb.ret(&[acc]);
            fb.set_pgo_entry_count(Some(0));
            fb.finish();
        }
        let base = mb.finish();
        verify_module(&base).unwrap();
        let f0 = &base.functions[0];
        assert!(f0.blocks.len() > 64, "expected > 64 blocks");
        assert!(f0.branch_weights.is_empty());
        assert_eq!(f0.pgo_entry_count, Some(0));

        // 1. Direct `GvnPass` (warms cached `CfgInfo` so `cfg_is_all_reachable` is true)
        //    followed by `MaterializeColdBlocksPass` under `-O3` and `-O2`.
        for level in [OptLevel::Default, OptLevel::Aggressive] {
            let run_direct = |fast: bool| -> Module {
                let mut m = base.clone();
                let mut cfg = OptPipelineConfig::for_level(level, target);
                cfg.verify_each = false;
                cfg.enable_feature_fast_reject = fast;
                let mut pipe = OptPipeline::empty(cfg);
                pipe.add_function_pass(GvnPass);
                pipe.add_function_pass(MaterializeColdBlocksPass);
                pipe.run_module(&mut m, None).unwrap();
                verify_module(&m).unwrap();
                m
            };
            let m_fast = run_direct(true);
            let m_off = run_direct(false);
            let cold_fast: Vec<bool> = m_fast.functions[0].blocks.iter().map(|b| b.cold).collect();
            let cold_off: Vec<bool> = m_off.functions[0].blocks.iter().map(|b| b.cold).collect();
            assert!(
                cold_off[1..].iter().all(|&c| c),
                "expected all non-entry blocks to be marked cold for pgo_entry_count == Some(0)"
            );
            assert_eq!(cold_fast, cold_off, "Block::cold flags diverged ({level:?}, {target:?})");
            assert_eq!(print_module(&m_fast), print_module(&m_off));
            assert_eq!(m_fast, m_off);
        }

        // 2. Full OptPipeline parity across all 5 optimization levels.
        for level in ALL_LEVELS {
            assert_pipeline_parity(&base, target, level, 1, "pgo_zero_over_64_blocks");
        }
    }
}
