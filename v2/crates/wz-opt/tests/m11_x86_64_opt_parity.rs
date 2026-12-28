//! Milestone 11C x86-64 (`x86_64-pc-windows-msvc` & `x86_64-unknown-linux-gnu`)
//! runtime-pass parity and Windows MSVC SEH verification tests.
//!
//! Verifies every newly x86-64-enabled `wz-opt` pass transforms representative IR,
//! passes `wz_ir::verify_module` (`verify_each = true`), preserves MSVC SEH funclets
//! (`CatchPad`/`CleanupPad`), and yields bit-identical `wz_ir::interp` results.

use std::cell::RefCell;

use wz_ir::{
    BlockId, CallingConv, ConstData, CpuFeatures, DataSection, ExternAction, FuncId, Function,
    FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, InterpConfig, InterpError, InterpStatus,
    InterpValue, Interpreter, Linkage, Module, ModuleBuilder, Opcode, Os, Pointer, ShadowMemory,
    Signature, TargetSpec, TypeId, ValueId, X86_64Features, verify_module,
};
use wz_opt::passes::range_inclusive::LoopBceVersionPass;
use wz_opt::passes::{
    FramelessFastPathSplitPass, RangeInclusiveOptPass, SimdLoopVecPass, SinkColdDefsPass,
};
use wz_opt::pipeline::FunctionAnalysisCache;
use wz_opt::{
    AnalysisCache, FunctionPass, ModulePass, OptLevel, OptPipeline, OptPipelineConfig,
    diff_check_module, diff_check_pass, diff_check_pipeline,
};

const X64_TARGETS: [&str; 2] = ["x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu"];

fn x64_target(triple: &str) -> TargetSpec {
    TargetSpec::parse(triple).unwrap()
}

fn live_op_count(f: &Function, op: Opcode) -> usize {
    (0..f.blocks.len())
        .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
        .filter(|&iid| f.insts[iid.index()].op == op)
        .count()
}

// =========================================================================
// 1. AllocationRegionPass (via post-LTO `-O3` pipeline, Win64 SEH & Linux)
// =========================================================================

#[derive(Default)]
struct TrackedHeap {
    live: Vec<(Pointer, InterpValue)>,
    sizes: Vec<usize>,
    fail_large: bool,
}

thread_local! {
    static TRACKED_HEAP: RefCell<TrackedHeap> = RefCell::default();
}

fn mock_alloc(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
    let InterpValue::Int { bits, .. } = args[0] else {
        panic!("expected i64 alloc size");
    };
    assert_eq!(args[1], InterpValue::i64(8));
    let ptr = TRACKED_HEAP.with_borrow_mut(|h| {
        h.sizes.push(bits as usize);
        if h.fail_large && bits > 16 {
            return Pointer::NULL;
        }
        let p = mem.alloc_external(&vec![0x5a; bits as usize], 8, true);
        h.live.push((p, args[0].clone()));
        p
    });
    Ok(ExternAction::Return(vec![InterpValue::Ptr(ptr)]))
}

fn mock_dealloc(_: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
    let InterpValue::Ptr(addr) = args[0] else {
        panic!("expected ptr dealloc arg");
    };
    assert_eq!(args[2], InterpValue::i64(8));
    TRACKED_HEAP.with_borrow_mut(|h| {
        let idx = h
            .live
            .iter()
            .position(|&(p, _)| p == addr)
            .expect("dealloc of unknown pointer");
        let (_, size) = h.live.swap_remove(idx);
        assert_eq!(args[1], size);
    });
    Ok(ExternAction::Return(vec![]))
}

fn run_alloc_region_interp(
    m: &Module,
    caller: FuncId,
    n: i64,
    fail_large: bool,
) -> (InterpStatus, Vec<usize>) {
    TRACKED_HEAP.set(TrackedHeap {
        fail_large,
        ..Default::default()
    });
    let mut vm = Interpreter::new(m, InterpConfig::default());
    vm.register_extern("__rust_alloc", mock_alloc);
    vm.register_extern("__rust_dealloc", mock_dealloc);
    let status = vm.run(caller, &[InterpValue::i64(n)]).unwrap().status;
    let heap = TRACKED_HEAP.take();
    assert!(heap.live.is_empty(), "leaked allocations: {:?}", heap.live);
    assert!(matches!(status, InterpStatus::Returned(_)));
    (status, heap.sizes)
}

fn build_alloc_region_module(target: TargetSpec) -> (Module, FuncId) {
    let mut m = Module::new(target);
    let mut internal_meta = FunctionMeta::new(target.features);
    internal_meta.linkage = Linkage::Internal;
    internal_meta.opt_level = OptLevel::Aggressive;
    let sig = |params, returns| Signature::new(params, returns, CallingConv::Rust);

    let alloc = m.declare_extern_func("__rust_alloc", sig(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR]));
    let free = m.declare_extern_func(
        "__rust_dealloc",
        sig(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![]),
    );
    let pers_name = if target.os == Os::Windows {
        "__CxxFrameHandler3"
    } else {
        "rust_eh_personality"
    };
    let pers = m.declare_extern_func(
        pers_name,
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );

    let build = m.define_function(
        "make_pair",
        sig(vec![TypeId::I64], vec![TypeId::PTR, TypeId::PTR]),
        Some(internal_meta.clone()),
    );
    let pair_ty = m.func_signature(build).unwrap().call_result_type().unwrap();
    let read = m.define_function(
        "digest_pair",
        sig(vec![TypeId::PTR], vec![TypeId::I64]),
        Some(internal_meta.clone()),
    );
    let drop = m.define_function(
        "release_pair",
        sig(vec![TypeId::PTR], vec![]),
        Some(internal_meta),
    );
    let mut caller_meta = FunctionMeta::new(target.features);
    caller_meta.linkage = Linkage::External;
    caller_meta.opt_level = OptLevel::Aggressive;
    caller_meta.personality = Some(pers);
    let caller = m.define_function(
        "consume_pair",
        sig(vec![TypeId::I64], vec![TypeId::I64]),
        Some(caller_meta),
    );

    // Recursive constructor `make_pair(depth) -> (ptr, ptr)` (fanout = 2).
    {
        let mut b = FunctionBuilder::new(m.defined_func_mut(build).unwrap());
        let [start, leaf, inner] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(start);
        let depth = b.param(0);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let null = b.const_zero(TypeId::PTR);
        let size = b.const_int(TypeId::I64, 16);
        let align = b.const_int(TypeId::I64, 8);
        let stop = b.icmp(ICmpPred::Eq, depth, zero);
        b.branch(stop, leaf, inner);
        for bb in [leaf, inner] {
            b.switch_to_block(bb);
            let mut fields = [[null; 2]; 2];
            if bb == inner {
                let next = b.sub(depth, one);
                for rec in &mut fields {
                    let child = b.call(build, &[next], pair_ty, None, None).unwrap();
                    *rec = [b.extract_result(child, 1), b.extract_result(child, 0)];
                }
            }
            let mut ptrs = Vec::with_capacity(2);
            for [x, y] in fields.into_iter().rev() {
                let ptr = b.call(alloc, &[size, align], TypeId::PTR, None, None).unwrap();
                b.store(ptr, x, 8);
                let tail = b.ptr_offset(ptr, align);
                b.store(tail, y, 8);
                ptrs.push(ptr);
            }
            b.ret(&[ptrs[1], ptrs[0]]);
        }
        b.finish();
    }

    // Address-insensitive reader & release-only destructor.
    for id in [read, drop] {
        let mut b = FunctionBuilder::new(m.defined_func_mut(id).unwrap());
        let [start, empty, recurse] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(start);
        let p = b.param(0);
        let align = b.const_int(TypeId::I64, 8);
        let null = b.const_zero(TypeId::PTR);
        let first = b.load(p, TypeId::PTR, 8);
        let stop = b.icmp(ICmpPred::Eq, first, null);
        b.branch(stop, empty, recurse);
        b.switch_to_block(empty);
        if id == read {
            let one = b.const_int(TypeId::I64, 1);
            b.ret(&[one]);
        } else {
            b.ret(&[]);
        }
        b.switch_to_block(recurse);
        let tail = b.ptr_offset(p, align);
        let last = b.load(tail, TypeId::PTR, 8);
        if id == read {
            let a = b.call(read, &[first], TypeId::I64, None, None).unwrap();
            let c = b.call(read, &[last], TypeId::I64, None, None).unwrap();
            let three = b.const_int(TypeId::I64, 3);
            let scaled = b.mul(three, a);
            let digest = b.add(scaled, c);
            b.ret(&[digest]);
        } else {
            let size = b.const_int(TypeId::I64, 16);
            for field in [first, last] {
                b.call(drop, &[field], TypeId::VOID, None, None);
                b.call(free, &[field, size, align], TypeId::VOID, None, None);
            }
            b.ret(&[]);
        }
        b.finish();
    }

    // Caller with target-appropriate unwind pad (MSVC CleanupPad on Windows, LandingPad on Linux).
    {
        let mut b = FunctionBuilder::new(m.defined_func_mut(caller).unwrap());
        let [entry, body, cont, unwind] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let slot = b.create_slot(16, 8);
        let root = b.addr_of_slot(slot);
        let eight = b.const_int(TypeId::I64, 8);
        let n = b.param(0);
        let (_, res) = b.invoke(build, &[n], pair_ty, body, unwind, None, None);
        b.switch_to_block(body);
        let a = b.extract_result(res.unwrap(), 0);
        let c = b.extract_result(res.unwrap(), 1);
        b.store(root, a, 8);
        let second = b.ptr_offset(root, eight);
        b.store(second, c, 8);
        let result = b.call(read, &[root], TypeId::I64, None, None).unwrap();
        b.invoke(drop, &[root], TypeId::VOID, cont, unwind, None, None);
        b.switch_to_block(cont);
        b.ret(&[result]);
        b.switch_to_block(unwind);
        if target.os == Os::Windows {
            let (_, tok) = b.cleanup_pad(None, &[]);
            b.cleanup_ret(tok, None);
        } else {
            let (_, lp) = b.landingpad(TypeId::PTR, pers, true, vec![]);
            b.resume(lp);
        }
        b.finish();
    }
    verify_module(&m).unwrap();
    (m, caller)
}

#[test]
fn allocation_region_batches_recursive_allocs_on_x86_64_win_and_linux() {
    for triple in X64_TARGETS {
        let target = x64_target(triple);
        let (before, caller) = build_alloc_region_module(target);
        let mut after = before.clone();
        let mut pipe = OptPipeline::for_post_lto(OptLevel::Aggressive, target);
        pipe.config_mut().verify_each = true;
        pipe.run_module(&mut after, None)
            .unwrap_or_else(|e| panic!("{triple}: post-LTO O3 failed: {e}"));
        verify_module(&after).unwrap();

        let after_caller = after
            .find_func_by_name("consume_pair")
            .expect("consume_pair must remain in optimized module");
        for n in 0..=5 {
            let (expected, sizes) = run_alloc_region_interp(&before, caller, n, false);
            let (actual, batch) = run_alloc_region_interp(&after, after_caller, n, false);
            assert_eq!(actual, expected, "{triple} n={n}: output mismatch");
            assert_eq!(
                batch,
                [sizes.iter().sum::<usize>()],
                "{triple} n={n}: AllocationRegion must batch all recursive allocations into one region"
            );
            let (fallback, reqs) = run_alloc_region_interp(&after, after_caller, n, true);
            assert_eq!(fallback, expected, "{triple} n={n}: OOM fallback mismatch");
            assert_eq!(&reqs[1..], &sizes[..], "{triple} n={n}: OOM fallback must replay exact allocs");
        }
    }
}

// =========================================================================
// 2. FpLoops (strict FP scale rewrite + hardware-FMA gating on x86-64)
// =========================================================================

fn build_fp_scale_chain_module(target: TargetSpec) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "fp_scale_chain",
        vec![TypeId::F64, TypeId::F64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut b = mb.build_function(fid);
    let [entry, head, exit] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let seed_x = b.param(0);
    let seed_y = b.param(1);
    let n = b.param(2);
    let k = b.const_f64(0.1);
    let h = b.const_f64(0.5);
    let delta = b.const_f64(0.25);
    let zero = b.const_int(TypeId::I64, 0);
    let one = b.const_int(TypeId::I64, 1);
    b.jump(head);

    b.switch_to_block(head);
    let (iv, i) = b.phi(TypeId::I64, &[(entry, zero)]);
    let (px, x) = b.phi(TypeId::F64, &[(entry, seed_x)]);
    let (py, y) = b.phi(TypeId::F64, &[(entry, seed_y)]);
    let prod = b.binop(Opcode::FMul, InstFlags::NONE, x, y);
    let mid = b.binop(Opcode::FMul, InstFlags::NONE, prod, k);
    let value = b.binop(Opcode::FMul, InstFlags::NONE, mid, h);
    let y_next = b.binop(Opcode::FAdd, InstFlags::NONE, y, delta);
    let next = b.add(i, one);
    let again = b.icmp(ICmpPred::Slt, next, n);
    b.branch(again, head, exit);
    b.add_phi_incoming(iv, head, next);
    b.add_phi_incoming(px, head, value);
    b.add_phi_incoming(py, head, y_next);

    b.switch_to_block(exit);
    let bits = b.cast(Opcode::Bitcast, value, TypeId::I64);
    b.ret(&[bits]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    (m, fid)
}

fn build_fp_fraction_loop_module(target: TargetSpec) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "fp_fraction_sum",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut b = mb.build_function(fid);
    let [entry, head, exit] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let n = b.param(0);
    let zero = b.const_int(TypeId::I64, 0);
    let one = b.const_int(TypeId::I64, 1);
    let zf = b.const_f64(0.0);
    let denom = b.const_f64(2_147_483_647.0);
    b.jump(head);

    b.switch_to_block(head);
    let (iv, i) = b.phi(TypeId::I64, &[(entry, zero)]);
    let (pa, acc) = b.phi(TypeId::F64, &[(entry, zf)]);
    let xi = b.cast(Opcode::SIToFP, i, TypeId::F64);
    let q = b.binop(Opcode::FDiv, InstFlags::NONE, xi, denom);
    let acc_next = b.binop(Opcode::FAdd, InstFlags::NONE, acc, q);
    let next = b.add(i, one);
    let more = b.icmp(ICmpPred::Slt, next, n);
    b.branch(more, head, exit);
    b.add_phi_incoming(iv, head, next);
    b.add_phi_incoming(pa, head, acc_next);

    b.switch_to_block(exit);
    let bits = b.cast(Opcode::Bitcast, acc_next, TypeId::I64);
    b.ret(&[bits]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    (m, fid)
}

#[test]
fn fp_loops_transforms_strict_fp_and_gates_fma_on_x86_64() {
    let combined_bits = (0.1f64 * 0.5f64).to_bits() as u128;
    for triple in X64_TARGETS {
        let base_target = x64_target(triple);
        let (before, fid) = build_fp_scale_chain_module(base_target);
        let mut pipe = OptPipeline::for_level(OptLevel::Aggressive, base_target);
        pipe.config_mut().verify_each = true;
        let after = diff_check_pipeline(
            &before,
            &pipe,
            fid,
            &[
                InterpValue::f64(3.1),
                InterpValue::f64(1.0),
                InterpValue::i64(6),
            ],
            InterpConfig::default(),
        )
        .unwrap_or_else(|e| panic!("{triple}: fp_scale_chain O3 failed: {e}"));
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let has_combined_const = f.aux_consts.iter().any(|c| {
            matches!(*c, ConstData::Float(bits) if bits == combined_bits)
        });
        assert!(
            has_combined_const && f.blocks.len() > 3,
            "{triple}: FpLoops scale::transform must guard and fold 0.1 * 0.5 -> 0.05"
        );
        for val in [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            1e-304,
            f64::from_bits(0x7ff8_0000_0000_1234),
        ] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[
                    InterpValue::f64(val),
                    InterpValue::f64(1.0),
                    InterpValue::i64(4),
                ],
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("{triple} val={val:?}: parity mismatch: {e}"));
        }

        // Baseline SSE2 (no FMA) MUST NOT lower FDiv -> Fma (would call libm `fma()`).
        let (frac_base, frac_id) = build_fp_fraction_loop_module(base_target);
        let mut base_pipe = OptPipeline::for_level(OptLevel::Aggressive, base_target);
        base_pipe.config_mut().verify_each = true;
        let frac_base_after = diff_check_pipeline(
            &frac_base,
            &base_pipe,
            frac_id,
            &[InterpValue::i64(16)],
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(
            live_op_count(frac_base_after.defined_func(frac_id).unwrap(), Opcode::Fma),
            0,
            "{triple} baseline SSE2 must not emit scalar Fma without hardware FMA"
        );

        // x86-64-v3 (AVX2 + FMA) MUST lower FDiv -> FMul + hardware Fma bit-identically.
        let mut v3_target = base_target;
        v3_target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let (frac_v3, frac_v3_id) = build_fp_fraction_loop_module(v3_target);
        let mut v3_pipe = OptPipeline::for_level(OptLevel::Aggressive, v3_target);
        v3_pipe.config_mut().verify_each = true;
        let frac_v3_after = diff_check_pipeline(
            &frac_v3,
            &v3_pipe,
            frac_v3_id,
            &[InterpValue::i64(16)],
            InterpConfig::default(),
        )
        .unwrap();
        assert!(
            live_op_count(frac_v3_after.defined_func(frac_v3_id).unwrap(), Opcode::Fma) >= 1,
            "{triple} x86-64-v3 must emit hardware Fma for integer-range FDiv"
        );
    }
}

// =========================================================================
// 3. FramelessFastPathSplitPass (Win64 4-reg & SysV64 6-reg parity)
// =========================================================================

fn build_frameless_split_module(target: TargetSpec, extra_gpr_args: usize) -> (Module, FuncId, FuncId) {
    let mut mb = ModuleBuilder::new(target);

    let slow_finish = mb.declare_function(
        "slow_finish",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(slow_finish);
        let (st, i) = (fb.param(0), fb.param(1));
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let cur = fb.load(st, TypeId::I64, 8);
        let c3 = fb.const_int(TypeId::I64, 3);
        let mul = fb.binop(Opcode::Mul, InstFlags::NONE, i, c3);
        let sum = fb.add(cur, mul);
        fb.ret(&[sum]);
        fb.finish();
    }

    let slow_update = mb.declare_function(
        "slow_update",
        vec![TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(slow_update);
        let (st, i) = (fb.param(0), fb.param(1));
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c2 = fb.const_int(TypeId::I64, 2);
        let next_i = fb.add(i, c2);
        fb.store(st, next_i, 8);
        let c8 = fb.const_int(TypeId::I64, 8);
        let mp = fb.ptr_offset(st, c8);
        let c0 = fb.const_int(TypeId::I64, 0);
        fb.store(mp, c0, 8);
        fb.ret(&[]);
        fb.finish();
    }

    let mut caller_params = vec![TypeId::PTR, TypeId::I64];
    caller_params.extend(std::iter::repeat_n(TypeId::I64, extra_gpr_args));
    let caller = mb.declare_function("scan_loop", caller_params, vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(caller);
        let (st, limit) = (fb.param(0), fb.param(1));
        let [
            entry,
            outer_hdr,
            inner_hdr,
            check_m1,
            check_m2,
            step,
            slow_ret,
            slow_restart,
            done,
        ] = std::array::from_fn(|_| fb.create_block());

        fb.switch_to_block(entry);
        let c8_e = fb.const_int(TypeId::I64, 8);
        let idx0 = fb.load(st, TypeId::I64, 8);
        let mp0 = fb.ptr_offset(st, c8_e);
        let mode0 = fb.load(mp0, TypeId::I64, 8);
        fb.jump(outer_hdr);

        fb.switch_to_block(outer_hdr);
        let (pi_idx, p_idx) = fb.phi(TypeId::I64, &[]);
        let (pi_mode, p_mode) = fb.phi(TypeId::I64, &[]);
        fb.jump(inner_hdr);

        fb.switch_to_block(inner_hdr);
        let (pi_i, p_i) = fb.phi(TypeId::I64, &[]);
        let at_end = fb.icmp(ICmpPred::Sge, p_i, limit);
        fb.branch(at_end, done, check_m1);

        fb.switch_to_block(check_m1);
        let c1 = fb.const_int(TypeId::I64, 1);
        let is_m1 = fb.icmp(ICmpPred::Eq, p_mode, c1);
        fb.branch(is_m1, slow_ret, check_m2);

        fb.switch_to_block(check_m2);
        let c2 = fb.const_int(TypeId::I64, 2);
        let is_m2 = fb.icmp(ICmpPred::Eq, p_mode, c2);
        fb.branch(is_m2, slow_restart, step);

        fb.switch_to_block(step);
        let one = fb.const_int(TypeId::I64, 1);
        let i_next = fb.add(p_i, one);
        fb.jump(inner_hdr);

        fb.switch_to_block(slow_ret);
        fb.set_block_cold(slow_ret, true);
        let sr = fb.call(slow_finish, &[st, p_i], TypeId::I64, None, None).unwrap();
        fb.ret(&[sr]);

        fb.switch_to_block(slow_restart);
        fb.set_block_cold(slow_restart, true);
        fb.call(slow_update, &[st, p_i], TypeId::VOID, None, None);
        let c8_r = fb.const_int(TypeId::I64, 8);
        let idx_r = fb.load(st, TypeId::I64, 8);
        let mp_r = fb.ptr_offset(st, c8_r);
        let mode_r = fb.load(mp_r, TypeId::I64, 8);
        fb.jump(outer_hdr);

        fb.switch_to_block(done);
        let mut out = p_i;
        for k in 0..extra_gpr_args {
            let extra = fb.param(2 + k);
            out = fb.add(out, extra);
        }
        fb.ret(&[out]);

        for (pred, v) in [(entry, idx0), (slow_restart, idx_r)] {
            fb.add_phi_incoming(pi_idx, pred, v);
        }
        for (pred, v) in [(entry, mode0), (slow_restart, mode_r)] {
            fb.add_phi_incoming(pi_mode, pred, v);
        }
        for (pred, v) in [(outer_hdr, p_idx), (step, i_next)] {
            fb.add_phi_incoming(pi_i, pred, v);
        }
        fb.finish();
    }

    let drv = mb.declare_function(
        "drv_scan",
        vec![TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(drv);
        let (init_i, init_m, lim) = (fb.param(0), fb.param(1), fb.param(2));
        let slot = fb.create_slot(16, 8);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let p0 = fb.addr_of_slot(slot);
        fb.store(p0, init_i, 8);
        let c8 = fb.const_int(TypeId::I64, 8);
        let p1 = fb.ptr_offset(p0, c8);
        fb.store(p1, init_m, 8);
        let mut call_args = vec![p0, lim];
        for k in 0..extra_gpr_args {
            call_args.push(fb.const_int(TypeId::I64, u128::try_from(k + 1).unwrap()));
        }
        let r = fb.call(caller, &call_args, TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();
    (m, caller, drv)
}

#[test]
fn frameless_fast_path_split_win64_and_sysv64_parity() {
    for triple in X64_TARGETS {
        let target = x64_target(triple);
        let (orig, caller, drv) = build_frameless_split_module(target, 0);
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        FramelessFastPathSplitPass
            .run(&mut opt, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(caller).unwrap();
        assert_eq!(live_op_count(f, Opcode::Call), 0, "{triple}: caller must become call-free");
        assert!(live_op_count(f, Opcode::TailCall) >= 2, "{triple}: must emit tail-call helpers");

        for (i0, mode, lim) in [(5, 0, 5), (1, 0, 6), (2, 1, 6), (2, 2, 7)] {
            diff_check_module(
                &orig,
                &opt,
                drv,
                &[InterpValue::i64(i0), InterpValue::i64(mode), InterpValue::i64(lim)],
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("{triple} ({i0},{mode},{lim}): {e}"));
        }
    }

    // 5-GPR caller fits SysV64 (6 GPR args) but exceeds Win64 (4 total reg args).
    for (triple, expect_split) in [
        ("x86_64-unknown-linux-gnu", true),
        ("x86_64-pc-windows-msvc", false),
    ] {
        let target = x64_target(triple);
        let (orig, caller, drv) = build_frameless_split_module(target, 3);
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        FramelessFastPathSplitPass
            .run(&mut opt, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&opt).unwrap();
        let f = opt.defined_func(caller).unwrap();
        assert_eq!(
            live_op_count(f, Opcode::Call) == 0,
            expect_split,
            "{triple}: 5-GPR ABI tail-call budget mismatch"
        );
        diff_check_module(
            &orig,
            &opt,
            drv,
            &[InterpValue::i64(2), InterpValue::i64(2), InterpValue::i64(7)],
            InterpConfig::default(),
        )
        .unwrap();
    }
}

// =========================================================================
// 4. LoopBceVersionPass (`checked_fill` subpass on x86-64 Win & Linux)
// =========================================================================

fn hash_slot_words(b: &mut FunctionBuilder<'_>, mem: ValueId, seed: ValueId) -> ValueId {
    let factor = b.const_int(TypeId::I64, 131);
    let mut h = seed;
    for j in 0..64u64 {
        let off = b.const_int(TypeId::I64, u128::from(j * 8));
        let p = b.ptr_offset(mem, off);
        let x = b.load(p, TypeId::I64, 8);
        let m = b.mul(h, factor);
        h = b.add(m, x);
    }
    h
}

#[test]
fn loop_bce_version_checked_fill_on_x86_64_win_and_linux() {
    for triple in X64_TARGETS {
        let target = x64_target(triple);
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "checked_fill_x64",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let [entry, hdr, check, store, fail, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let base_idx = b.param(0);
            let len_in = b.param(1);
            let fill_in = b.param(2);
            let zero = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let three = b.const_int(TypeId::I64, 3);
            let count = b.const_int(TypeId::I64, 48);
            let slot = b.create_slot(512, 8);
            let mem = b.addr_of_slot(slot);
            for j in 0..64u64 {
                let off = b.const_int(TypeId::I64, u128::from(j * 8));
                let p = b.ptr_offset(mem, off);
                let init = b.const_int(TypeId::I64, u128::from(j * 17 + 3));
                b.store(p, init, 8);
            }
            let off_ptr = b.const_int(TypeId::I64, 64);
            let off_len = b.const_int(TypeId::I64, 72);
            let ptr_addr = b.ptr_offset(mem, off_ptr);
            let len_addr = b.ptr_offset(mem, off_len);
            let base_off = b.binop(Opcode::Shl, InstFlags::NONE, base_idx, three);
            let base_init = b.ptr_offset(mem, base_off);
            b.store(ptr_addr, base_init, 8);
            b.store(len_addr, len_in, 8);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (iv_phi, iv) = b.phi(TypeId::I64, &[(entry, zero)]);
            let more = b.icmp(ICmpPred::Slt, iv, count);
            b.branch(more, check, exit);

            b.switch_to_block(check);
            let next = b.add(iv, one);
            let base = b.load(ptr_addr, TypeId::PTR, 8);
            let len = b.load(len_addr, TypeId::I64, 8);
            let ok = b.icmp(ICmpPred::Ult, iv, len);
            b.branch(ok, store, fail);

            b.switch_to_block(store);
            let bytes = b.binop(Opcode::Shl, InstFlags::NONE, iv, three);
            let dst = b.ptr_offset(base, bytes);
            b.store(dst, fill_in, 8);
            b.add_phi_incoming(iv_phi, store, next);
            b.jump(hdr);

            b.switch_to_block(fail);
            let tag = b.const_int(TypeId::I64, 0xdead_beef);
            let s0 = b.binop(Opcode::Xor, InstFlags::NONE, tag, iv);
            let s1 = b.add(s0, len);
            let fail_hash = hash_slot_words(&mut b, mem, s1);
            b.ret(&[fail_hash]);

            b.switch_to_block(exit);
            let ok_hash = hash_slot_words(&mut b, mem, zero);
            b.ret(&[ok_hash]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &LoopBceVersionPass,
            fid,
            &[InterpValue::i64(10), InterpValue::i64(48), InterpValue::i64(-1)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap_or_else(|e| panic!("{triple}: LoopBceVersionPass failed: {e}"));
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let vec_stores = f
            .insts
            .iter()
            .enumerate()
            .filter(|&(idx, inst)| {
                f.inst_links[idx].block.is_valid()
                    && inst.op == Opcode::Store
                    && f.value_type(ValueId::new(f.inst_raw_operands(inst)[1]))
                        == Some(TypeId::V128_I64)
            })
            .count();
        assert_eq!(vec_stores, 24, "{triple}: checked_fill must emit 24 V128_I64 stores");

        for &(bidx, len, val) in &[
            (10i64, 54i64, 0x1234_5678_9abc_def0u64 as i64),
            (10, 0, -1),
            (10, 20, -1),
            (4, 48, 99), // overlaps metadata slot -> must take scalar fallback
        ] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::i64(bidx), InterpValue::i64(len), InterpValue::i64(val)],
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("{triple} ({bidx},{len},{val}): {e}"));
        }
    }
}

// =========================================================================
// 5. RangeInclusiveOptPass (`conditional_exchange` on x86-64 Win & Linux)
// =========================================================================

#[test]
fn range_inclusive_conditional_exchange_on_x86_64_win_and_linux() {
    for triple in X64_TARGETS {
        let target = x64_target(triple);
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "exchange_x64",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let [pre, outer, h, swap, skip, next, latch, exit] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let slot = b.create_slot(16, 8);
            let p = b.addr_of_slot(slot);
            let stride = b.const_int(TypeId::I64, 8);
            let q = b.ptr_offset(p, stride);
            b.store(p, b.param(0), 8);
            b.store(q, b.param(1), 8);
            let zero = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let count = b.const_int(TypeId::I64, 3);
            b.jump(outer);

            b.switch_to_block(outer);
            let (j_id, j) = b.phi(TypeId::I64, &[(pre, zero)]);
            b.jump(h);

            b.switch_to_block(h);
            let (k_id, k) = b.phi(TypeId::I64, &[(outer, zero)]);
            let x = b.load(p, TypeId::I64, 8);
            let y = b.load(q, TypeId::I64, 8);
            let cmp = b.icmp(ICmpPred::Slt, x, y);
            b.branch(cmp, swap, skip);

            b.switch_to_block(swap);
            b.store(p, y, 8);
            b.store(q, x, 8);
            b.jump(next);

            b.switch_to_block(skip);
            b.jump(next);

            b.switch_to_block(next);
            let more_k = b.add(k, one);
            b.add_phi_incoming(k_id, next, more_k);
            let ck = b.icmp(ICmpPred::Ult, more_k, count);
            b.branch(ck, h, latch);

            b.switch_to_block(latch);
            let more_j = b.add(j, one);
            b.add_phi_incoming(j_id, latch, more_j);
            let cj = b.icmp(ICmpPred::Ult, more_j, count);
            b.branch(cj, outer, exit);

            b.switch_to_block(exit);
            let a = b.load(p, TypeId::I64, 8);
            let c = b.load(q, TypeId::I64, 8);
            let diff = b.sub(a, c);
            b.ret(&[diff]);
            b.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &RangeInclusiveOptPass,
            fid,
            &[InterpValue::i64(1), InterpValue::i64(4)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap_or_else(|e| panic!("{triple}: RangeInclusiveOptPass failed: {e}"));
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let ptr_selects = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Select && f.value_type(inst.result) == Some(TypeId::PTR)
            })
            .count();
        assert_eq!(ptr_selects, 2, "{triple}: conditional_exchange must emit 2 pointer Selects");

        for [a, c] in [[7i64, 2], [-1, -1], [i64::MIN, i64::MAX]] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::i64(a), InterpValue::i64(c)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

// =========================================================================
// 6. SinkColdDefsPass (`sink_cold_args` & `sink_remat` on x86-64 Win & Linux)
// =========================================================================

#[test]
fn sink_cold_args_and_sink_remat_on_x86_64_win_and_linux() {
    for triple in X64_TARGETS {
        let target = x64_target(triple);

        // 6a: `sink_cold_args` moves a shared rodata `AddrOfGlobal` out of a hot loop into cold calls.
        {
            let mut mb = ModuleBuilder::new(target);
            let obj = mb.add_data("descriptor", 8, DataSection::Rodata, vec![0; 8]);
            let report = mb.declare_function(
                "report",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(report);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let v = fb.load(fb.param(0), TypeId::I64, 8);
                fb.ret(&[v]);
                fb.finish();
            }
            let fid = mb.declare_function(
                "two_cold_checks",
                vec![TypeId::I1, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (head, first, second) = {
                let mut b = mb.build_function(fid);
                let [pre, head, more, first, second, done, pad] =
                    std::array::from_fn(|_| b.create_block());
                b.switch_to_block(pre);
                b.jump(head);
                b.switch_to_block(head);
                let addr = b.addr_of_data(obj);
                b.branch(b.param(0), more, first);
                b.switch_to_block(more);
                b.branch(b.param(1), head, second);
                b.switch_to_block(first);
                b.set_block_cold(first, true);
                let (_, r1) = b.invoke(report, &[addr], TypeId::I64, done, pad, None, None);
                b.switch_to_block(second);
                b.set_block_cold(second, true);
                let r2 = b.call(report, &[addr], TypeId::I64, None, None).unwrap();
                b.jump(done);
                b.switch_to_block(done);
                let (_, out) = b.phi(TypeId::I64, &[(first, r1.unwrap()), (second, r2)]);
                b.ret(&[out]);
                b.switch_to_block(pad);
                let (_, tok) = b.cleanup_pad(None, &[]);
                b.cleanup_ret(tok, None);
                b.finish();
                (head, first, second)
            };
            let before = mb.finish();
            verify_module(&before).unwrap();

            let mut after = before.clone();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let snapshot = after.clone();
            SinkColdDefsPass
                .run(
                    after.defined_func_mut(fid).unwrap(),
                    Some(&snapshot),
                    &cfg,
                    &mut FunctionAnalysisCache::new(),
                )
                .unwrap();
            verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            let count_global = |bb: BlockId| {
                f.block_insts(bb)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::AddrOfGlobal)
                    .count()
            };
            assert_eq!(
                [count_global(head), count_global(first), count_global(second)],
                [0, 1, 1],
                "{triple}: sink_cold_args must sink rodata AddrOfGlobal out of loop into cold calls"
            );
            for (p0, p1) in [(false, false), (true, false)] {
                diff_check_module(
                    &before,
                    &after,
                    fid,
                    &[InterpValue::bool_val(p0), InterpValue::bool_val(p1)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }

        // 6b: `sink_remat` rematerializes cross-call `ICmp` and shared immediate `Add` on x86-64.
        {
            let mut mb = ModuleBuilder::new(target);
            let i = TypeId::I64;
            let step = mb.declare_function("step", vec![i; 5], vec![i], CallingConv::C);
            {
                let mut sb = mb.build_function(step);
                let sbb = sb.create_block();
                sb.switch_to_block(sbb);
                let sum = (1..5).fold(sb.param(0), |a, k| sb.add(a, sb.param(k)));
                sb.ret(&[sum]);
                sb.finish();
            }
            let fid = mb.declare_function("dispatch", vec![i; 5], vec![i], CallingConv::C);
            {
                let mut b = mb.build_function(fid);
                let [bb0, in1, a2, in2, a3, in3, a4, in4, exit] =
                    std::array::from_fn(|_| b.create_block());
                b.switch_to_block(bb0);
                let [c, r, k0, k1, k2] = std::array::from_fn(|k| b.param(k));
                let [z, one, two, lim] = [0, 1, 2, 5].map(|n| b.const_int(i, n));
                let next_k = b.add(k0, one);
                let (cp1, rp2) = (b.add(c, one), b.add(r, two));
                let (b_cp1, b_rp2) = (
                    b.icmp(ICmpPred::Uge, cp1, lim),
                    b.icmp(ICmpPred::Uge, rp2, lim),
                );
                let oob1 = b.binop(Opcode::Or, InstFlags::NONE, b_cp1, b_rp2);
                b.branch(oob1, a2, in1);

                b.switch_to_block(in1);
                let t1 = b.add(cp1, rp2);
                let r1 = b.call(step, &[cp1, rp2, next_k, k1, k2], i, None, None).unwrap();
                let s1 = b.add(t1, r1);
                b.jump(a2);

                b.switch_to_block(a2);
                let (_, acc1) = b.phi(i, &[(bb0, z), (in1, s1)]);
                let (cp2, rp1) = (b.add(c, two), b.add(r, one));
                let (b_cp2, b_rp1) = (
                    b.icmp(ICmpPred::Uge, cp2, lim),
                    b.icmp(ICmpPred::Uge, rp1, lim),
                );
                let oob2 = b.binop(Opcode::Or, InstFlags::NONE, b_cp2, b_rp1);
                b.branch(oob2, a3, in2);

                b.switch_to_block(in2);
                let t2 = b.add(cp2, rp1);
                let r2 = b.call(step, &[cp2, rp1, next_k, k1, k2], i, None, None).unwrap();
                let s2 = b.add(acc1, r2);
                let s2b = b.add(s2, t2);
                b.jump(a3);

                b.switch_to_block(a3);
                let (_, acc2) = b.phi(i, &[(a2, acc1), (in2, s2b)]);
                let oob3 = b.binop(Opcode::Or, InstFlags::NONE, b_cp1, b_rp1);
                b.branch(oob3, a4, in3);

                b.switch_to_block(in3);
                let t3 = b.add(cp1, rp1);
                let r3 = b.call(step, &[cp1, rp1, next_k, k1, k2], i, None, None).unwrap();
                let s3 = b.add(acc2, r3);
                let s3b = b.add(s3, t3);
                b.jump(a4);

                b.switch_to_block(a4);
                let (_, acc3) = b.phi(i, &[(a3, acc2), (in3, s3b)]);
                let oob4 = b.binop(Opcode::Or, InstFlags::NONE, b_cp2, b_rp2);
                b.branch(oob4, exit, in4);

                b.switch_to_block(in4);
                let t4 = b.add(cp2, rp2);
                let r4 = b.call(step, &[cp2, rp2, next_k, k1, k2], i, None, None).unwrap();
                let s4 = b.add(acc3, r4);
                let s4b = b.add(s4, t4);
                b.jump(exit);

                b.switch_to_block(exit);
                let (_, acc4) = b.phi(i, &[(a4, acc3), (in4, s4b)]);
                b.ret(&[acc4]);
                b.finish();
            }
            let mut before = mb.finish();
            before.defined_func_mut(step).unwrap().meta.no_inline = true;
            verify_module(&before).unwrap();

            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let args = [2, 1, 7, 11, 13].map(InterpValue::i64);
            let after = diff_check_pass(
                &before,
                &SinkColdDefsPass,
                fid,
                &args,
                cfg,
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("{triple}: SinkColdDefsPass remat failed: {e}"));
            verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            assert!(
                live_op_count(f, Opcode::ICmp) > live_op_count(before.defined_func(fid).unwrap(), Opcode::ICmp),
                "{triple}: sink_remat must clone cross-call ICmps into local use blocks"
            );
        }
    }
}

// =========================================================================
// 7. SimdLoopVecPass (`Bswap`, `BitRev`, `Clz` on x86-64 SSE2 & AVX2)
// =========================================================================

fn build_bitop_vec_module(target: TargetSpec, elem_ty: TypeId, with_bswap: bool, with_clz: bool) -> (Module, FuncId, FuncId) {
    let elem_bytes = match elem_ty {
        TypeId::I8 => 1u64,
        TypeId::I16 => 2,
        TypeId::I32 => 4,
        TypeId::I64 => 8,
        _ => unreachable!(),
    };
    let shift = elem_bytes.trailing_zeros() as u128;
    let align = elem_bytes as u32;
    let count: u64 = 69;

    let mut mb = ModuleBuilder::new(target);
    let k = mb.declare_function(
        "bitop_kernel",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let (dst, src, n) = (fb.param(0), fb.param(1), fb.param(2));
        let [entry, hdr, body, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let csh = fb.const_int(TypeId::I64, shift);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);

        fb.switch_to_block(body);
        let off = if shift == 0 {
            iv
        } else {
            fb.binop(Opcode::Shl, InstFlags::NONE, iv, csh)
        };
        let ps = fb.ptr_offset(src, off);
        let x = fb.load(ps, elem_ty, align);
        let cur = if with_bswap {
            fb.unop(Opcode::Bswap, InstFlags::NONE, x)
        } else {
            x
        };
        let rev = fb.unop(Opcode::BitRev, InstFlags::NONE, cur);
        let res = if with_clz {
            let lz = fb.unop(Opcode::Clz, InstFlags::NONE, rev);
            fb.binop(Opcode::Xor, InstFlags::NONE, rev, lz)
        } else {
            rev
        };
        let pd = fb.ptr_offset(dst, off);
        fb.store(pd, res, align);
        let iv_next = fb.add(iv, c1);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let total = (count * elem_bytes) as u32;
        let s_src = fb.create_slot(total, align.max(8));
        let s_dst = fb.create_slot(total, align.max(8));
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let ps = fb.addr_of_slot(s_src);
        let pd = fb.addr_of_slot(s_dst);
        for i in 0..count {
            let off = fb.const_int(TypeId::I64, u128::from(i * elem_bytes));
            let p = fb.ptr_offset(ps, off);
            let raw = i.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(0x1357);
            let mask = if elem_bytes == 8 {
                u64::MAX
            } else {
                (1u64 << (elem_bytes * 8)) - 1
            };
            let v = fb.const_int(elem_ty, u128::from(raw & mask));
            fb.store(p, v, align);
        }
        let cn = fb.const_int(TypeId::I64, u128::from(count));
        fb.call(k, &[pd, ps, cn], TypeId::VOID, None, None);
        let mut acc = fb.const_int(TypeId::I64, 0);
        for i in 0..count {
            let off = fb.const_int(TypeId::I64, u128::from(i * elem_bytes));
            let p = fb.ptr_offset(pd, off);
            let v = fb.load(p, elem_ty, align);
            let v64 = if elem_ty == TypeId::I64 {
                v
            } else {
                fb.cast(Opcode::ZExt, v, TypeId::I64)
            };
            acc = fb.add(acc, v64);
        }
        fb.ret(&[acc]);
        fb.finish();
    }
    let m = mb.finish();
    verify_module(&m).unwrap();
    (m, k, entry)
}

#[test]
fn simd_loop_vec_bswap_bitrev_clz_on_x86_64_win_and_linux() {
    let cases = [
        (TypeId::I8, false, true),
        (TypeId::I16, true, true),
        (TypeId::I32, true, true),
        (TypeId::I64, true, false),
    ];
    for triple in X64_TARGETS {
        for use_avx2 in [false, true] {
            let mut target = x64_target(triple);
            if use_avx2 {
                target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
            }
            for (elem_ty, with_bswap, with_clz) in cases {
                let (before, k, entry) =
                    build_bitop_vec_module(target, elem_ty, with_bswap, with_clz);
                let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
                let after = diff_check_pass(
                    &before,
                    &SimdLoopVecPass,
                    entry,
                    &[],
                    cfg,
                    InterpConfig::default(),
                )
                .unwrap_or_else(|e| {
                    panic!("{triple} avx2={use_avx2} ty={elem_ty:?}: SimdLoopVecPass failed: {e}")
                });
                verify_module(&after).unwrap();

                let f = after.defined_func(k).unwrap();
                let has_vec_op = |op: Opcode| {
                    (0..f.blocks.len())
                        .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                        .any(|iid| {
                            let inst = f.insts[iid.index()];
                            inst.op == op && f.value_type(inst.result).is_some_and(TypeId::is_vec)
                        })
                };
                assert!(
                    has_vec_op(Opcode::BitRev),
                    "{triple} avx2={use_avx2} ty={elem_ty:?}: expected vector BitRev"
                );
                if with_bswap {
                    assert!(
                        has_vec_op(Opcode::Bswap),
                        "{triple} avx2={use_avx2} ty={elem_ty:?}: expected vector Bswap"
                    );
                }
                if with_clz {
                    assert!(
                        has_vec_op(Opcode::Clz),
                        "{triple} avx2={use_avx2} ty={elem_ty:?}: expected vector Clz"
                    );
                }
            }
        }
    }
}

// =========================================================================
// 8. Windows MSVC SEH (`CatchPad` & `CleanupPad`) full `-O2`/`-O3` safety
// =========================================================================

#[test]
fn msvc_seh_catchpad_and_cleanuppad_survive_o2_and_o3_x86_64_pipeline() {
    let target = x64_target("x86_64-pc-windows-msvc");
    let mut mb = ModuleBuilder::new(target);
    let pers = mb.declare_extern(
        "__CxxFrameHandler3",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let type_desc = mb.add_data("SEH_RUST_PANIC_TD", 8, DataSection::Rodata, vec![0; 24]);
    let cold_msg = mb.add_data("SEH_COLD_MSG", 8, DataSection::Rodata, vec![1; 16]);
    let may_throw = mb.declare_extern(
        "may_throw",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
    );
    let cleanup_drop = mb.declare_extern(
        "cleanup_drop",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
    );

    let mut meta = FunctionMeta::new(target.features);
    meta.personality = Some(pers);
    meta.opt_level = OptLevel::Aggressive;

    // Function A: CatchSwitch + CatchPad + CatchRet combined with a hot loop and cold invoke.
    let f_catch = mb.declare_function_with_meta(
        "seh_catch_with_hot_loop",
        Signature::new(vec![TypeId::I64, TypeId::I1], vec![TypeId::I64], CallingConv::Rust),
        meta.clone(),
    );
    {
        let mut fb = mb.build_function(f_catch);
        let [
            entry,
            hdr,
            body,
            cold_call,
            cont,
            cs_bb,
            cp_bb,
            merge,
        ] = std::array::from_fn(|_| fb.create_block());
        let n = fb.param(0);
        let flag = fb.param(1);

        fb.switch_to_block(entry);
        let td_ptr = fb.addr_of_data(type_desc);
        let msg_ptr = fb.addr_of_data(cold_msg);
        let catch_slot = fb.create_slot(8, 8);
        let catch_ptr = fb.addr_of_slot(catch_slot);
        let zero32 = fb.const_int(TypeId::I32, 0);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let fallback_v = fb.const_int(TypeId::I64, 42);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let (acc_id, acc) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let more = fb.icmp(ICmpPred::Slt, iv, n);
        fb.branch(more, body, cold_call);

        fb.switch_to_block(body);
        let next_acc = fb.add(acc, iv);
        let next_iv = fb.add(iv, one);
        fb.add_phi_incoming(iv_id, body, next_iv);
        fb.add_phi_incoming(acc_id, body, next_acc);
        fb.branch(flag, hdr, cold_call);

        fb.switch_to_block(cold_call);
        fb.set_block_cold(cold_call, true);
        let (_, thrown) = fb.invoke(may_throw, &[acc], TypeId::I64, cont, cs_bb, None, None);

        fb.switch_to_block(cont);
        let loaded = fb.load(msg_ptr, TypeId::I64, 8);
        let ok_res = fb.add(thrown.unwrap(), loaded);
        fb.jump(merge);

        fb.switch_to_block(cs_bb);
        let (_, cs_tok) = fb.catch_switch(None, vec![cp_bb], None);

        fb.switch_to_block(cp_bb);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[td_ptr, zero32, catch_ptr]);
        fb.call(cleanup_drop, &[msg_ptr], TypeId::VOID, None, Some(cp_tok));
        fb.catch_ret(cp_tok, merge);

        fb.switch_to_block(merge);
        let (_, res) = fb.phi(TypeId::I64, &[(cont, ok_res), (cp_bb, fallback_v)]);
        fb.ret(&[res]);
        fb.finish();
    }

    // Function B: CleanupPad + funclet-scoped Call + CleanupRet with invoke in loop.
    let f_clean = mb.declare_function_with_meta(
        "seh_cleanup_with_loop",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        meta,
    );
    {
        let mut fb = mb.build_function(f_clean);
        let [entry, hdr, step, step_cont, done, cleanup_bb] =
            std::array::from_fn(|_| fb.create_block());
        let n = fb.param(0);

        fb.switch_to_block(entry);
        let slot = fb.create_slot(16, 8);
        let sp = fb.addr_of_slot(slot);
        let msg_ptr = fb.addr_of_data(cold_msg);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        fb.store(sp, zero, 8);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let (acc_id, acc) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let more = fb.icmp(ICmpPred::Slt, iv, n);
        fb.branch(more, step, done);

        fb.switch_to_block(step);
        let (_, r) = fb.invoke(may_throw, &[iv], TypeId::I64, step_cont, cleanup_bb, None, None);

        fb.switch_to_block(step_cont);
        let next_acc = fb.add(acc, r.unwrap());
        let next_iv = fb.add(iv, one);
        fb.add_phi_incoming(iv_id, step_cont, next_iv);
        fb.add_phi_incoming(acc_id, step_cont, next_acc);
        fb.jump(hdr);

        fb.switch_to_block(done);
        fb.call(cleanup_drop, &[msg_ptr], TypeId::VOID, None, None);
        fb.ret(&[acc]);

        fb.switch_to_block(cleanup_bb);
        let (_, tok) = fb.cleanup_pad(None, &[]);
        fb.call(cleanup_drop, &[sp], TypeId::VOID, None, Some(tok));
        fb.cleanup_ret(tok, None);
        fb.finish();
    }

    let orig = mb.finish();
    verify_module(&orig).unwrap();

    for level in [OptLevel::Default, OptLevel::Aggressive] {
        let mut m = orig.clone();
        let mut pipe = OptPipeline::for_level(level, target);
        pipe.config_mut().verify_each = true;
        pipe.run_module(&mut m, None)
            .unwrap_or_else(|e| panic!("MSVC SEH module failed under {level:?}: {e}"));
        verify_module(&m).unwrap();
    }
}
