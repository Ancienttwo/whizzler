//! End-to-end Node/V8 execution tests for Wasm32 SIMD128, Relaxed-SIMD,
//! `0xFE` Threads/Atomics, `memory.size`/`memory.grow`, custom WASI
//! `import_module` (`wasi_snapshot_preview1`), and `-multivalue` sret demotion.

use std::path::{Path, PathBuf};
use std::process::Command;

use wz_ir::{
    AtomicOrder, AtomicRmwOp, CallingConv, CpuFeatures, FCmpPred, InstFlags, ModuleBuilder, Opcode,
    Signature, TargetSpec, TypeId, WasmFeatures, WasmSimdOp, verify_module,
};
use wz_target::OptLevel;
use wz_wasm::encode::{SEC_IMPORT, WASM_MAGIC_VERSION};
use wz_wasm::leb128::read_uleb128_u32;
use wz_wasm::{WasmError, compile_module};

fn discover_rust_lld() -> Option<PathBuf> {
    if let Ok(out) = Command::new("rustc").args(["--print", "sysroot"]).output()
        && out.status.success()
    {
        let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if let Some(found) = find_rust_lld_in_sysroot(Path::new(&sysroot)) {
            return Some(found);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let toolchains = PathBuf::from(home).join(".rustup").join("toolchains");
        if let Ok(entries) = std::fs::read_dir(&toolchains) {
            let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort();
            for tc in dirs.into_iter().rev() {
                if let Some(found) = find_rust_lld_in_sysroot(&tc) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn find_rust_lld_in_sysroot(sysroot: &Path) -> Option<PathBuf> {
    let lib_dir = sysroot.join("lib").join("rustlib");
    let entries = std::fs::read_dir(&lib_dir).ok()?;
    for entry in entries.flatten() {
        let candidate = entry.path().join("bin").join("rust-lld");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn discover_node() -> Option<PathBuf> {
    if let Ok(out) = Command::new("node").arg("--version").output()
        && out.status.success()
    {
        return Some(PathBuf::from("node"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        let nvm_dir = PathBuf::from(home).join(".nvm").join("versions").join("node");
        if let Ok(entries) = std::fs::read_dir(&nvm_dir) {
            let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort();
            for ver in dirs.into_iter().rev() {
                let candidate = ver.join("bin").join("node");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn link_and_run(
    rust_lld: &Path,
    node: &Path,
    obj_bytes: &[u8],
    extra_lld_args: &[&str],
    tag: &str,
    js_driver: &str,
) -> String {
    let dir = std::env::temp_dir().join(format!("wz_wasm_simd_{}_{}", std::process::id(), tag));
    let _ = std::fs::create_dir_all(&dir);
    let obj_path = dir.join("mod.o");
    let wasm_path = dir.join("mod.wasm");
    std::fs::write(&obj_path, obj_bytes).expect("write .o");

    let mut cmd = Command::new(rust_lld);
    cmd.args([
        "-flavor",
        "wasm",
        "--no-entry",
        "--export-all",
        "--allow-undefined",
    ]);
    cmd.args(extra_lld_args);
    cmd.arg("-o").arg(&wasm_path).arg(&obj_path);
    let link_out = cmd.output().expect("invoke rust-lld");
    assert!(
        link_out.status.success(),
        "rust-lld failed for {tag}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(node)
        .arg("-e")
        .arg(js_driver)
        .arg(&wasm_path)
        .output()
        .expect("invoke node");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run_out.status.success(),
        "node failed for {tag}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
    String::from_utf8_lossy(&run_out.stdout).trim().to_owned()
}

fn target_with(features: WasmFeatures) -> TargetSpec {
    TargetSpec::parse("wasm32-unknown-unknown")
        .unwrap()
        .with_features(CpuFeatures::Wasm32(features))
        .unwrap()
}

// ===========================================================================
// 1. SIMD128: integer/float/shuffle/swizzle/bitmask/dot/extmul/extadd_pairwise/
//    q15mulr/all_true/any_true/masked load-store/V256 split
// ===========================================================================

#[test]
fn e2e_wasm_simd128_v8_execution() {
    let target = target_with(WasmFeatures {
        simd128: true,
        ..WasmFeatures::baseline()
    });
    let mut mb = ModuleBuilder::new(target);

    // 1. `i32x4_arith_and_extract(a0, b0) -> i32`: splat + add + mul + lane extract
    let f1 = mb.declare_function(
        "i32x4_arith",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f1);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let va = fb.vec_splat(a, TypeId::V128_I32);
        let vb = fb.vec_splat(b, TypeId::V128_I32);
        let sum = fb.add(va, vb);
        let c3 = fb.const_int(TypeId::I32, 3);
        let v3 = fb.vec_splat(c3, TypeId::V128_I32);
        let prod = fb.mul(sum, v3);
        let lane = fb.vec_extract_lane(prod, 2);
        fb.ret(&[lane]);
        fb.finish();
    }

    // 2. `f32x4_ops_and_cmp() -> i32`: float add/sqrt/ceil/floor/trunc + fcmp + bitmask
    let f2 = mb.declare_function("f32x4_ops", vec![], vec![TypeId::I32], CallingConv::Wasm);
    {
        let mut fb = mb.build_function(f2);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let mut bytes = [0u8; 64];
        for (i, v) in [4.0f32, 9.0, 16.0, 25.0].iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let vf = fb.const_vec(TypeId::V128_F32, &bytes[..16]);
        let sq = fb.unop(Opcode::FSqrt, InstFlags::NONE, vf); // [2, 3, 4, 5]
        let three = fb.const_float_bits(TypeId::F32, 3.0f32.to_bits() as u128);
        let v3 = fb.vec_splat(three, TypeId::V128_F32);
        let gt_mask = fb.fcmp(FCmpPred::Ogt, sq, v3); // [0, 0, -1, -1]
        let bm = fb.wasm_simd(WasmSimdOp::Bitmask, &[gt_mask], TypeId::I32); // 0b1100 = 12
        let sum_f = fb.vec_reduce(Opcode::VecReduceAdd, sq); // 14.0
        let sum_i = fb.cast(Opcode::FPToSISat, sum_f, TypeId::I32);
        let out = fb.add(bm, sum_i); // 12 + 14 = 26
        fb.ret(&[out]);
        fb.finish();
    }

    // 3. `simd_wasm_ops() -> i32`: swizzle, any_true, all_true, dot, extadd_pairwise,
    //    extmul_low/high, q15mulr_sat_s, shuffle, i8x16 sat add, masked load/store
    let f3 = mb.declare_function("simd_wasm_ops", vec![], vec![TypeId::I32], CallingConv::Wasm);
    {
        let mut fb = mb.build_function(f3);
        let bb = fb.create_block();
        fb.switch_to_block(bb);

        // Swizzle: table = [10, 20, 30, 40, ...], idx = [3, 2, 1, 0, 99, ...] -> [40, 30, 20, 10, 0, ...]
        let mut tbl = [0u8; 16];
        for (i, b) in tbl.iter_mut().enumerate() {
            *b = ((i + 1) * 10) as u8;
        }
        let mut idx = [99u8; 16];
        idx[0] = 3;
        idx[1] = 2;
        idx[2] = 1;
        idx[3] = 0;
        let vt = fb.const_vec(TypeId::V128_I8, &tbl);
        let vi = fb.const_vec(TypeId::V128_I8, &idx);
        let swz = fb.wasm_simd(WasmSimdOp::Swizzle, &[vt, vi], TypeId::V128_I8);
        let swz0 = fb.vec_extract_lane(swz, 0); // 40
        let swz4 = fb.vec_extract_lane(swz, 4); // 0 (OOB)

        // any_true & all_true
        let any_t = fb.wasm_simd(WasmSimdOp::AnyTrue, &[swz], TypeId::I32); // 1
        let all_t = fb.wasm_simd(WasmSimdOp::AllTrue, &[vt], TypeId::I32); // 1 (all non-zero)
        let all_f = fb.wasm_simd(WasmSimdOp::AllTrue, &[swz], TypeId::I32); // 0 (lane 4 is 0)

        // dot_i16x8_s: [1, 2, 3, 4, 5, 6, 7, 8] dot [2, 2, 2, 2, 1, 1, 1, 1] -> [6, 14, 11, 15]
        let mut d1 = [0u8; 16];
        let mut d2 = [0u8; 16];
        for (i, v) in [1i16, 2, 3, 4, 5, 6, 7, 8].iter().enumerate() {
            d1[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [2i16, 2, 2, 2, 1, 1, 1, 1].iter().enumerate() {
            d2[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
        let vd1 = fb.const_vec(TypeId::V128_I16, &d1);
        let vd2 = fb.const_vec(TypeId::V128_I16, &d2);
        let dot = fb.wasm_simd(WasmSimdOp::DotI32I16, &[vd1, vd2], TypeId::V128_I32);
        let dot_sum = fb.vec_reduce(Opcode::VecReduceAdd, dot); // 6 + 14 + 11 + 15 = 46

        // extadd_pairwise_i8x16_u on [1, 2, 3, 4, ...] -> [3, 7, ...]
        let mut p8 = [0u8; 16];
        for (i, b) in p8.iter_mut().enumerate() {
            *b = (i + 1) as u8;
        }
        let vp8 = fb.const_vec(TypeId::V128_I8, &p8);
        let pair_u = fb.wasm_simd(WasmSimdOp::ExtAddPairwiseU, &[vp8], TypeId::V128_I16);
        let pair0 = fb.vec_extract_lane(pair_u, 0); // 1 + 2 = 3

        // extmul_low_i16x8_s on [1, 2, 3, 4, ...] * [2, 2, 2, 2, ...] -> [2, 4, 6, 8]
        let extm = fb.wasm_simd(WasmSimdOp::ExtMulLowS, &[vd1, vd2], TypeId::V128_I32);
        let extm3 = fb.vec_extract_lane(extm, 3); // 4 * 2 = 8

        // q15mulr_sat_s: round((16384 * 16384 + 16384) >> 15) = 8192
        let q_val = fb.const_int(TypeId::I16, 16384);
        let vq = fb.vec_splat(q_val, TypeId::V128_I16);
        let qres = fb.wasm_simd(WasmSimdOp::Q15MulrSatS, &[vq, vq], TypeId::V128_I16);
        let q0 = fb.vec_extract_lane(qres, 0); // 8192

        // V256 split widen (V128_I8 -> V256_I16) + V256 add + extract upper half lane 15
        let wide = fb.cast(Opcode::ZExt, vp8, TypeId::V256_I16);
        let wide_sum = fb.add(wide, wide); // [2, 4, ..., 32]
        let n15 = fb.vec_extract_lane(wide_sum, 15); // 32 (half -> 16)
        let one16 = fb.const_int(TypeId::I16, 1);
        let n15_half = fb.binop(Opcode::LShr, InstFlags::NONE, n15, one16); // 16

        // Masked load/store using load32_lane / store32_lane on stack slot
        let slot = fb.create_slot(16, 16);
        let ptr = fb.addr_of_slot(slot);
        let z = fb.const_zero(TypeId::V128_I32);
        fb.store(ptr, z, 16);
        let mut mask_b = [0u8; 16];
        mask_b[4..8].copy_from_slice(&(-1i32).to_le_bytes()); // lane 1 active
        let vmask = fb.const_vec(TypeId::V128_I32, &mask_b);
        let c77 = fb.const_int(TypeId::I32, 77);
        let v77 = fb.vec_splat(c77, TypeId::V128_I32);
        fb.vec_masked_store(ptr, vmask, v77, 4);
        let mloaded = fb.vec_masked_load(ptr, vmask, z, 4);
        let ml1 = fb.vec_extract_lane(mloaded, 1); // 77

        // Shuffle i32x4 reverse
        let shuf = fb.vec_shuffle(dot, dot, &[3, 2, 1, 0]);
        let shuf0 = fb.vec_extract_lane(shuf, 0); // 15

        // Combine all results deterministically:
        // 40 + 0 + 1 + 1 + 0 + 46 + 3 + 8 + 8192 + 16 + 77 + 15 = 8399
        let mut acc = fb.cast(Opcode::ZExt, swz0, TypeId::I32);
        let swz4_i = fb.cast(Opcode::ZExt, swz4, TypeId::I32);
        acc = fb.add(acc, swz4_i);
        acc = fb.add(acc, any_t);
        acc = fb.add(acc, all_t);
        acc = fb.add(acc, all_f);
        acc = fb.add(acc, dot_sum);
        let pair0_i = fb.cast(Opcode::ZExt, pair0, TypeId::I32);
        acc = fb.add(acc, pair0_i);
        acc = fb.add(acc, extm3);
        let q0_i = fb.cast(Opcode::ZExt, q0, TypeId::I32);
        acc = fb.add(acc, q0_i);
        let n15_i = fb.cast(Opcode::ZExt, n15_half, TypeId::I32);
        acc = fb.add(acc, n15_i);
        acc = fb.add(acc, ml1);
        acc = fb.add(acc, shuf0);
        fb.ret(&[acc]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("simd128 IR valid");
    let obj = compile_module(&module, false, OptLevel::Default).expect("compile simd128");
    assert_eq!(&obj[0..8], &WASM_MAGIC_VERSION);

    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  console.log(`${e.i32x4_arith(10, 5)},${e.f32x4_ops()},${e.simd_wasm_ops()}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let out = link_and_run(&rust_lld, &node, &obj, &[], "simd128", js);
    assert_eq!(out, "45,26,8399");
}

// ===========================================================================
// 2. Relaxed-SIMD: relaxed_swizzle, relaxed_madd, relaxed_laneselect,
//    relaxed_min/max, relaxed_dot, relaxed_trunc
// ===========================================================================

#[test]
fn e2e_wasm_relaxed_simd_v8_execution() {
    let target = target_with(WasmFeatures {
        simd128: true,
        relaxed_simd: true,
        ..WasmFeatures::baseline()
    });
    let mut mb = ModuleBuilder::new(target);

    let f = mb.declare_function("relaxed_test", vec![], vec![TypeId::I32], CallingConv::Wasm);
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);

        // relaxed_swizzle
        let mut tbl = [0u8; 16];
        for (i, b) in tbl.iter_mut().enumerate() {
            *b = (i as u8) + 1;
        }
        let idx = [15u8, 0, 1, 2, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let vt = fb.const_vec(TypeId::V128_I8, &tbl);
        let vi = fb.const_vec(TypeId::V128_I8, &idx);
        let rswz = fb.wasm_simd(WasmSimdOp::RelaxedSwizzle, &[vt, vi], TypeId::V128_I8);
        let rswz0 = fb.vec_extract_lane(rswz, 0); // 16

        // relaxed_madd: 2.0 * 3.0 + 4.0 = 10.0
        let f2 = fb.const_float_bits(TypeId::F32, 2.0f32.to_bits() as u128);
        let f3 = fb.const_float_bits(TypeId::F32, 3.0f32.to_bits() as u128);
        let f4 = fb.const_float_bits(TypeId::F32, 4.0f32.to_bits() as u128);
        let v2 = fb.vec_splat(f2, TypeId::V128_F32);
        let v3 = fb.vec_splat(f3, TypeId::V128_F32);
        let v4 = fb.vec_splat(f4, TypeId::V128_F32);
        let madd = fb.wasm_simd(WasmSimdOp::RelaxedMadd, &[v2, v3, v4], TypeId::V128_F32);
        let madd_i = fb.wasm_simd(WasmSimdOp::RelaxedTruncS, &[madd], TypeId::V128_I32);
        let madd0 = fb.vec_extract_lane(madd_i, 0); // 10

        // relaxed_min / relaxed_max
        let rmin = fb.wasm_simd(WasmSimdOp::RelaxedMin, &[v2, v4], TypeId::V128_F32);
        let rmax = fb.wasm_simd(WasmSimdOp::RelaxedMax, &[v2, v4], TypeId::V128_F32);
        let rmin_i = fb.wasm_simd(WasmSimdOp::RelaxedTruncS, &[rmin], TypeId::V128_I32);
        let rmax_i = fb.wasm_simd(WasmSimdOp::RelaxedTruncS, &[rmax], TypeId::V128_I32);
        let min0 = fb.vec_extract_lane(rmin_i, 0); // 2
        let max0 = fb.vec_extract_lane(rmax_i, 0); // 4

        // relaxed_laneselect (i32x4)
        let mut mb_bytes = [0u8; 16];
        mb_bytes[0..4].copy_from_slice(&(-1i32).to_le_bytes()); // lane 0 selects a (10)
        let vmask = fb.const_vec(TypeId::V128_I32, &mb_bytes);
        let lsel = fb.wasm_simd(
            WasmSimdOp::RelaxedLaneselect,
            &[madd_i, rmin_i, vmask],
            TypeId::V128_I32,
        );
        let lsel0 = fb.vec_extract_lane(lsel, 0); // 10
        let lsel1 = fb.vec_extract_lane(lsel, 1); // 2

        // relaxed_dot_i8x16_i7x16_add_s: [1;16] dot [2;16] + [100;4] -> [108;4]
        let c1 = fb.const_int(TypeId::I8, 1);
        let c2 = fb.const_int(TypeId::I8, 2);
        let c100 = fb.const_int(TypeId::I32, 100);
        let va8 = fb.vec_splat(c1, TypeId::V128_I8);
        let vb8 = fb.vec_splat(c2, TypeId::V128_I8);
        let vacc = fb.vec_splat(c100, TypeId::V128_I32);
        let rdot = fb.wasm_simd(
            WasmSimdOp::RelaxedDot,
            &[va8, vb8, vacc],
            TypeId::V128_I32,
        );
        let rdot0 = fb.vec_extract_lane(rdot, 0); // 108

        // Total: 16 + 10 + 2 + 4 + 10 + 2 + 108 = 152
        let mut acc = fb.cast(Opcode::ZExt, rswz0, TypeId::I32);
        acc = fb.add(acc, madd0);
        acc = fb.add(acc, min0);
        acc = fb.add(acc, max0);
        acc = fb.add(acc, lsel0);
        acc = fb.add(acc, lsel1);
        acc = fb.add(acc, rdot0);
        fb.ret(&[acc]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("relaxed-simd IR valid");
    let obj = compile_module(&module, false, OptLevel::Default).expect("compile relaxed-simd");

    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  console.log(`${instance.exports.relaxed_test()}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let out = link_and_run(&rust_lld, &node, &obj, &[], "relaxed_simd", js);
    assert_eq!(out, "152");
}

// ===========================================================================
// 3. Memory Size/Grow + 0xFE Threads/Atomics (shared WebAssembly.Memory in V8)
// ===========================================================================

#[test]
fn e2e_wasm_atomics_and_memory_ops_v8_execution() {
    let target = target_with(WasmFeatures {
        atomics: true,
        bulk_memory: true,
        ..WasmFeatures::baseline()
    });
    let mut mb = ModuleBuilder::new(target);

    // `mem_and_atomics(addr: ptr) -> i32`:
    //   - checks memory.size (>= 1), grows by 1 page, checks new size
    //   - atomic.store(addr, 10)
    //   - old = atomic.rmw.add(addr, 5) -> 10 (mem becomes 15)
    //   - (old2, ok) = atomic.cmpxchg(addr, 15, 42) -> (15, 1) (mem becomes 42)
    //   - fence
    //   - cur = atomic.load(addr) -> 42
    //   - wait_res = memory.atomic.wait32(addr, 999, 0) -> 1 (not-equal!)
    //   - notify_res = memory.atomic.notify(addr, 1) -> 0
    //   - returns (s1 - s0)*1000 + old + old2 + ok + cur + wait_res + notify_res
    //     = 1000 + 10 + 15 + 1 + 42 + 1 + 0 = 1069
    let f = mb.declare_function(
        "mem_and_atomics",
        vec![TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let addr = fb.param(0);

        let s0 = fb.mem_size(0);
        let one = fb.const_int(TypeId::I32, 1);
        let _prev = fb.mem_grow(one, 0);
        let s1 = fb.mem_size(0);
        let ds = fb.sub(s1, s0);
        let c1000 = fb.const_int(TypeId::I32, 1000);
        let ds_scaled = fb.mul(ds, c1000);

        let c10 = fb.const_int(TypeId::I32, 10);
        let c5 = fb.const_int(TypeId::I32, 5);
        let c15 = fb.const_int(TypeId::I32, 15);
        let c42 = fb.const_int(TypeId::I32, 42);
        let c999 = fb.const_int(TypeId::I32, 999);
        let zero64 = fb.const_int(TypeId::I64, 0);

        // The actual address is aligned. A weaker IR guarantee must still
        // emit the natural Wasm atomic alignment for all four operations.
        fb.atomic_store(addr, c10, 1, AtomicOrder::SeqCst);
        let old = fb.atomic_rmw(AtomicRmwOp::Add, addr, c5, 1, AtomicOrder::SeqCst);
        let cas = fb.atomic_cmpxchg(
            addr,
            c15,
            c42,
            1,
            AtomicOrder::SeqCst,
            AtomicOrder::SeqCst,
            false,
        );
        let old2 = fb.extract_result(cas, 0);
        let ok1 = fb.extract_result(cas, 1);
        let ok = fb.cast(Opcode::ZExt, ok1, TypeId::I32);
        fb.fence(AtomicOrder::SeqCst, false);
        let cur = fb.atomic_load(addr, TypeId::I32, 1, AtomicOrder::SeqCst);
        let wait_r = fb.atomic_wait(addr, c999, zero64, 4);
        let notify_r = fb.atomic_notify(addr, one, 4);

        let mut acc = fb.add(ds_scaled, old);
        acc = fb.add(acc, old2);
        acc = fb.add(acc, ok);
        acc = fb.add(acc, cur);
        acc = fb.add(acc, wait_r);
        acc = fb.add(acc, notify_r);
        fb.ret(&[acc]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("atomics IR valid");
    let obj = compile_module(&module, false, OptLevel::Default).expect("compile atomics");

    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const memory = new WebAssembly.Memory({ initial: 2, maximum: 4, shared: true });
  const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
  console.log(`${instance.exports.mem_and_atomics(1024)}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let out = link_and_run(
        &rust_lld,
        &node,
        &obj,
        &[
            "--import-memory",
            "--shared-memory",
            "--max-memory=262144",
        ],
        "atomics_mem",
        js,
    );
    assert_eq!(out, "1069");
}

// ===========================================================================
// 4. Custom WASI `import_module = "wasi_snapshot_preview1"` linking in Node
// ===========================================================================

#[test]
fn e2e_wasi_import_module_emits_real_module_and_links_in_node() {
    let target = TargetSpec::parse("wasm32-wasip1").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let ext_id = mb.declare_extern_in_module(
        "wasi_snapshot_preview1",
        "clock_time_get",
        Signature::new(
            vec![TypeId::I32, TypeId::I64, TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Wasm,
        ),
    );

    let f = mb.declare_function(
        "call_wasi_clock",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let clk_id = fb.param(0);
        let prec = fb.const_int(TypeId::I64, 1);
        let slot = fb.create_slot(8, 8);
        let ptr = fb.addr_of_slot(slot);
        let err = fb
            .call(ext_id, &[clk_id, prec, ptr], TypeId::I32, None, None)
            .unwrap();
        let ts = fb.load(ptr, TypeId::I64, 8);
        let ts_i32 = fb.cast(Opcode::Trunc, ts, TypeId::I32);
        let res = fb.add(err, ts_i32);
        fb.ret(&[res]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("wasi import IR valid");
    let obj = compile_module(&module, false, OptLevel::Default).expect("compile wasi import");

    // Verify the Import section in the `.o` binary explicitly contains `"wasi_snapshot_preview1"`.
    let mut pos = 8usize;
    let mut found_wasi_import = false;
    while pos < obj.len() {
        let id = obj[pos];
        pos += 1;
        let len = read_uleb128_u32(&obj, &mut pos).unwrap() as usize;
        let payload = &obj[pos..pos + len];
        pos += len;
        if id == SEC_IMPORT {
            let s = String::from_utf8_lossy(payload);
            if s.contains("wasi_snapshot_preview1") && s.contains("clock_time_get") {
                found_wasi_import = true;
            }
        }
    }
    assert!(
        found_wasi_import,
        "expected Import section to contain wasi_snapshot_preview1::clock_time_get"
    );

    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  let mem;
  const imports = {
    wasi_snapshot_preview1: {
      clock_time_get(id, prec, outPtr) {
        const view = new DataView(mem.buffer);
        view.setBigUint64(outPtr, BigInt(id) * 100n + BigInt(prec) * 7n, true);
        return 0;
      }
    }
  };
  const { instance } = await WebAssembly.instantiate(bytes, imports);
  mem = instance.exports.memory;
  console.log(`${instance.exports.call_wasi_clock(3)}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let out = link_and_run(&rust_lld, &node, &obj, &[], "wasi_import", js);
    assert_eq!(out, "307");
}

// ===========================================================================
// 5. `-multivalue` sret demotion (i128 + multi-return caller/callee in Node)
// ===========================================================================

#[test]
fn e2e_no_multivalue_sret_demotion_in_node() {
    let target = target_with(WasmFeatures {
        multivalue: false,
        ..WasmFeatures::baseline()
    });
    let mut mb = ModuleBuilder::new(target);

    // Callee returning `i128` (2x i64 -> demoted to leading `sret` i32 param under `-multivalue`)
    let f_make = mb.declare_function(
        "make_i128",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I128],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_make);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let lo = fb.param(0);
        let hi = fb.param(1);
        let lo128 = fb.cast(Opcode::ZExt, lo, TypeId::I128);
        let hi128 = fb.cast(Opcode::ZExt, hi, TypeId::I128);
        let sh64 = fb.const_int(TypeId::I128, 64);
        let hi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, hi128, sh64);
        let combined = fb.binop(Opcode::Or, InstFlags::NONE, lo128, hi_sh);
        fb.ret(&[combined]);
        fb.finish();
    }

    // Callee returning two `i32`s (`[I32, I32]`)
    let f_pair = mb.declare_function(
        "make_pair",
        vec![TypeId::I32],
        vec![TypeId::I32, TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_pair);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let c10 = fb.const_int(TypeId::I32, 10);
        let c20 = fb.const_int(TypeId::I32, 20);
        let a = fb.add(x, c10);
        let b = fb.add(x, c20);
        fb.ret(&[a, b]);
        fb.finish();
    }

    // Caller invoking both demoted functions and combining results into a single `i64`
    let f_entry = mb.declare_function(
        "test_demoted_calls",
        vec![TypeId::I32],
        vec![TypeId::I64],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let pair_ty = TypeId::pair(TypeId::I32, TypeId::I32).unwrap();
        let p = fb.call(f_pair, &[x], pair_ty, None, None).unwrap();
        let p0 = fb.extract_result(p, 0);
        let p1 = fb.extract_result(p, 1);
        let lo = fb.cast(Opcode::ZExt, p0, TypeId::I64);
        let hi = fb.cast(Opcode::ZExt, p1, TypeId::I64);
        let v128 = fb.call(f_make, &[lo, hi], TypeId::I128, None, None).unwrap();
        let sh64 = fb.const_int(TypeId::I128, 64);
        let top = fb.binop(Opcode::LShr, InstFlags::NONE, v128, sh64);
        let lo_out = fb.cast(Opcode::Trunc, v128, TypeId::I64);
        let hi_out = fb.cast(Opcode::Trunc, top, TypeId::I64);
        let c1000 = fb.const_int(TypeId::I64, 1000);
        let hi_scaled = fb.mul(hi_out, c1000);
        let sum = fb.add(hi_scaled, lo_out);
        fb.ret(&[sum]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("-multivalue IR valid");
    let obj = compile_module(&module, false, OptLevel::Default).expect("compile -multivalue");

    // Verify no `multivalue` in target_features custom section.
    let obj_str = String::from_utf8_lossy(&obj);
    assert!(
        !obj_str.contains("multivalue"),
        "-multivalue build must not emit +multivalue target feature"
    );

    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  // x=5 -> p0=15, p1=25 -> hi*1000 + lo = 25015
  console.log(`${instance.exports.test_demoted_calls(5)}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let out = link_and_run(&rust_lld, &node, &obj, &[], "no_multivalue", js);
    assert_eq!(out, "25015");
}

// ===========================================================================
// 6. Fail-closed feature gating (SIMD without +simd128, wait without +atomics)
// ===========================================================================

#[test]
fn fail_closed_when_simd128_or_atomics_disabled() {
    // AtomicWait without `+atomics` must fail closed.
    let no_atomics = target_with(WasmFeatures {
        atomics: false,
        ..WasmFeatures::baseline()
    });
    let mut mb = ModuleBuilder::new(no_atomics);
    let f = mb.declare_function(
        "bad_wait",
        vec![TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        let z32 = fb.const_int(TypeId::I32, 0);
        let z64 = fb.const_int(TypeId::I64, 0);
        let r = fb.atomic_wait(p, z32, z64, 4);
        fb.ret(&[r]);
        fb.finish();
    }
    let m = mb.finish();
    assert!(matches!(
        compile_module(&m, false, OptLevel::Default),
        Err(WasmError::Unsupported(_))
    ));

    // V128 without `+simd128` must fail closed.
    let no_simd = target_with(WasmFeatures {
        simd128: false,
        ..WasmFeatures::baseline()
    });
    let mut mb2 = ModuleBuilder::new(no_simd);
    let f2 = mb2.declare_function("bad_simd", vec![], vec![TypeId::I32], CallingConv::Wasm);
    {
        let mut fb = mb2.build_function(f2);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let z = fb.const_zero(TypeId::V128_I32);
        let lane = fb.vec_extract_lane(z, 0);
        fb.ret(&[lane]);
        fb.finish();
    }
    let m2 = mb2.finish();
    assert!(matches!(
        compile_module(&m2, false, OptLevel::Default),
        Err(WasmError::Unsupported(_))
    ));
}

// ===========================================================================
// 7. Track D: IEEE-754 `f16` arithmetic, comparisons, loads/stores, and casts
// ===========================================================================

#[test]
fn e2e_wasm_f16_arith_and_casts_in_node() {
    let target = target_with(WasmFeatures::baseline());
    let mut mb = ModuleBuilder::new(target);

    // `f16_arith_bits(a_bits: i16, b_bits: i16) -> i32`:
    //   - bitcast i16 -> f16, round-trip through 2-byte stack store/load
    //   - sum = a + b, prod = a * b, fma = fma(a, b, sum)
    //   - cmp = (a < b) ? 1 : 0
    //   - returns (sum_bits as u16) | ((prod_bits as u16) << 16)
    let f_arith = mb.declare_function(
        "f16_arith_bits",
        vec![TypeId::I16, TypeId::I16],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_arith);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a_i = fb.param(0);
        let b_i = fb.param(1);
        let a_f = fb.cast(Opcode::Bitcast, a_i, TypeId::F16);
        let b_f = fb.cast(Opcode::Bitcast, b_i, TypeId::F16);

        // Round-trip through 2-byte linear-memory stack slot.
        let slot = fb.create_slot(4, 2);
        let p0 = fb.addr_of_slot(slot);
        let c2 = fb.const_int(TypeId::I32, 2);
        let p1 = fb.ptr_offset(p0, c2);
        fb.store(p0, a_f, 2);
        fb.store(p1, b_f, 2);
        let a = fb.load(p0, TypeId::F16, 2);
        let b = fb.load(p1, TypeId::F16, 2);

        let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
        let prod = fb.binop(Opcode::FMul, InstFlags::NONE, a, b);
        let sum_i16 = fb.cast(Opcode::Bitcast, sum, TypeId::I16);
        let prod_i16 = fb.cast(Opcode::Bitcast, prod, TypeId::I16);
        let sum_u32 = fb.cast(Opcode::ZExt, sum_i16, TypeId::I32);
        let prod_u32 = fb.cast(Opcode::ZExt, prod_i16, TypeId::I32);
        let sh16 = fb.const_int(TypeId::I32, 16);
        let hi = fb.binop(Opcode::Shl, InstFlags::NONE, prod_u32, sh16);
        let packed = fb.binop(Opcode::Or, InstFlags::NONE, sum_u32, hi);
        fb.ret(&[packed]);
        fb.finish();
    }

    // `f16_cmp_and_casts(x: i32) -> i32`:
    //   - tests SIToFP(i32 -> f16), FPExt(f16 -> f32/f64), FPTrunc(f32/f64 -> f16),
    //     FPToSISat(f16 -> i32), FCmp, FNeg, FAbs, subnormal f16 round-trip, and
    //     single-rounded f64 -> f16 RNE tie behavior.
    let f_casts = mb.declare_function(
        "f16_cmp_and_casts",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_casts);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0); // e.g. 7
        let h_x = fb.cast(Opcode::SIToFP, x, TypeId::F16); // 7.0f16
        let h_neg = fb.unop(Opcode::FNeg, InstFlags::NONE, h_x); // -7.0f16
        let h_abs = fb.unop(Opcode::FAbs, InstFlags::NONE, h_neg); // 7.0f16
        let lt = fb.fcmp(FCmpPred::Olt, h_neg, h_abs); // 1
        let lt_i = fb.cast(Opcode::ZExt, lt, TypeId::I32);

        // FMA in f16: 7.0 * 3.0 + 2.0 = 23.0 -> i32(23)
        let h_3 = fb.const_float_bits(TypeId::F16, 0x4200); // 3.0f16
        let h_2 = fb.const_float_bits(TypeId::F16, 0x4000); // 2.0f16
        let fma_v = fb.fma(h_abs, h_3, h_2);
        let fma_i = fb.cast(Opcode::FPToSISat, fma_v, TypeId::I32); // 23

        // Subnormal f16 (0x0001 = 2^-24) -> f32 -> f16 preserves exact 0x0001
        let sub_h = fb.const_float_bits(TypeId::F16, 0x0001);
        let sub_f32 = fb.cast(Opcode::FPExt, sub_h, TypeId::F32);
        let sub_rt = fb.cast(Opcode::FPTrunc, sub_f32, TypeId::F16);
        let sub_bits = fb.cast(Opcode::Bitcast, sub_rt, TypeId::I16);
        let sub_i = fb.cast(Opcode::ZExt, sub_bits, TypeId::I32); // 1

        // Single-rounded f64 -> f16:
        //   tie_even = 1.0 + 2^-11 -> rounds to even 0x3C00
        //   above_tie = 1.0 + 2^-11 + 2^-30 -> rounds up to 0x3C01
        let tie_f64 = fb.const_float_bits(
            TypeId::F64,
            (1.0f64 + 2.0f64.powi(-11)).to_bits() as u128,
        );
        let above_f64 = fb.const_float_bits(
            TypeId::F64,
            (1.0f64 + 2.0f64.powi(-11) + 2.0f64.powi(-30)).to_bits() as u128,
        );
        let tie_h = fb.cast(Opcode::FPTrunc, tie_f64, TypeId::F16);
        let above_h = fb.cast(Opcode::FPTrunc, above_f64, TypeId::F16);
        let tie_i = fb.cast(Opcode::Bitcast, tie_h, TypeId::I16);
        let above_i = fb.cast(Opcode::Bitcast, above_h, TypeId::I16);
        let tie_u = fb.cast(Opcode::ZExt, tie_i, TypeId::I32);
        let above_u = fb.cast(Opcode::ZExt, above_i, TypeId::I32);
        let diff = fb.sub(above_u, tie_u); // 0x3C01 - 0x3C00 = 1

        // Expected: lt_i(1) + fma_i(23) + sub_i(1) + diff(1) = 26
        let t0 = fb.add(lt_i, fma_i);
        let t1 = fb.add(t0, sub_i);
        let out = fb.add(t1, diff);
        fb.ret(&[out]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("f16 IR valid");
    let obj = compile_module(&module, false, OptLevel::Default).expect("compile f16");

    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  // 1.5f16 = 0x3E00, 2.5f16 = 0x4100 -> sum = 4.0f16 (0x4400), prod = 3.75f16 (0x4380)
  const packed = e.f16_arith_bits(0x3E00, 0x4100) >>> 0;
  const sumBits = packed & 0xFFFF;
  const prodBits = (packed >>> 16) & 0xFFFF;
  const casts = e.f16_cmp_and_casts(7);
  console.log(`${sumBits.toString(16)},${prodBits.toString(16)},${casts}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let out = link_and_run(&rust_lld, &node, &obj, &[], "f16_arith", js);
    assert_eq!(out, "4400,4380,26");
}

// ===========================================================================
// 8. Track D: `f128` 2×i64 + leading `sret` ABI & `__addtf3`/`__eqtf2` calls
// ===========================================================================

#[test]
fn e2e_wasm_f128_abi_and_softfloat_in_node() {
    let target = target_with(WasmFeatures::baseline());
    let mut mb = ModuleBuilder::new(target);

    // `f128_abs_neg_ret(in_ptr: ptr) -> f128`:
    //   - loads f128, computes abs then neg, returns f128 via implicit leading `sret` i32!
    let f_abs_neg = mb.declare_function(
        "f128_abs_neg_ret",
        vec![TypeId::PTR],
        vec![TypeId::F128],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_abs_neg);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        let v = fb.load(p, TypeId::F128, 16);
        let a = fb.unop(Opcode::FAbs, InstFlags::NONE, v);
        let n = fb.unop(Opcode::FNeg, InstFlags::NONE, a);
        fb.ret(&[n]);
        fb.finish();
    }

    // `f128_pipeline(a_ptr: ptr, b_ptr: ptr, out_add: ptr, out_neg: ptr) -> i32`:
    //   - loads `a`, `b` (f128)
    //   - computes `sum = FAdd(a, b)` -> invokes `__addtf3(sret, a_lo, a_hi, b_lo, b_hi)`
    //   - stores `sum` at `out_add`
    //   - calls `f128_abs_neg_ret(a_ptr)` via internal implicit `sret` ABI and stores at `out_neg`
    //   - returns `FCmp(Oeq, a, b)` -> invokes `__eqtf2(a_lo, a_hi, b_lo, b_hi)`
    let f_pipe = mb.declare_function(
        "f128_pipeline",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_pipe);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a_ptr = fb.param(0);
        let b_ptr = fb.param(1);
        let out_add = fb.param(2);
        let out_neg = fb.param(3);

        let a = fb.load(a_ptr, TypeId::F128, 16);
        let b = fb.load(b_ptr, TypeId::F128, 16);
        let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
        fb.store(out_add, sum, 16);

        let neg_v = fb
            .call(f_abs_neg, &[a_ptr], TypeId::F128, None, None)
            .unwrap();
        fb.store(out_neg, neg_v, 16);

        let eq = fb.fcmp(FCmpPred::Oeq, a, b);
        let eq_i = fb.cast(Opcode::ZExt, eq, TypeId::I32);
        fb.ret(&[eq_i]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("f128 IR valid");
    let obj = compile_module(&module, false, OptLevel::Default).expect("compile f128");

    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  let mem;
  let addCalls = 0;
  const imports = {
    env: {
      // Exact Wasm32 compiler-builtins TF ABI: leading sret i32 + 2x i64 per f128
      __addtf3(sret, aLo, aHi, bLo, bHi) {
        addCalls++;
        const view = new DataView(mem.buffer);
        view.setBigUint64(sret, BigInt.asUintN(64, aLo + bLo), true);
        view.setBigUint64(sret + 8, BigInt.asUintN(64, aHi + bHi), true);
      },
      __eqtf2(aLo, aHi, bLo, bHi) {
        return (aLo === bLo && aHi === bHi) ? 0 : 1;
      }
    }
  };
  const { instance } = await WebAssembly.instantiate(bytes, imports);
  mem = instance.exports.memory;
  const view = new DataView(mem.buffer);
  // a = (0x1122334455667788, 0x3fff000000000000) (+1.0f128-like bit pattern)
  // b = (0x0101010101010101, 0x0001000000000000)
  view.setBigUint64(1024, 0x1122334455667788n, true);
  view.setBigUint64(1032, 0x3fff000000000000n, true);
  view.setBigUint64(1040, 0x0101010101010101n, true);
  view.setBigUint64(1048, 0x0001000000000000n, true);

  const eqDiff = instance.exports.f128_pipeline(1024, 1040, 1056, 1072);
  const eqSame = instance.exports.f128_pipeline(1024, 1024, 1088, 1104);

  const addLo = view.getBigUint64(1056, true).toString(16);
  const addHi = view.getBigUint64(1064, true).toString(16);
  const negLo = view.getBigUint64(1072, true).toString(16);
  const negHi = view.getBigUint64(1080, true).toString(16);
  console.log(`${addCalls},${eqDiff},${eqSame},${addLo},${addHi},${negLo},${negHi}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let out = link_and_run(&rust_lld, &node, &obj, &[], "f128_abi", js);
    assert_eq!(
        out,
        "2,0,1,1223344556677889,4000000000000000,1122334455667788,bfff000000000000"
    );
}

// ===========================================================================
// 9. Track D: C-variadic `sig.variadic` call + `Opcode::VaStart` in Node/V8
// ===========================================================================

#[test]
fn e2e_wasm_c_variadic_va_start_in_node() {
    let target = target_with(WasmFeatures::baseline());
    let mut mb = ModuleBuilder::new(target);

    // Variadic callee: `var_sum(fixed: i32, ...) -> i32`
    // Reads `(var_i32: i32, var_i64: i64, var_f64: f64)` via `VaStart` using
    // natural Wasm32 C ABI alignment (4B, 8B, 8B) and returns their sum + fixed.
    let mut var_sig = Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::C);
    var_sig.variadic = true;
    let f_callee = mb.declare_function_sig("var_sum", var_sig);
    {
        let mut fb = mb.build_function(f_callee);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let fixed = fb.param(0);

        // `va_list` is a 4-byte pointer slot on wasm32.
        let va_slot = fb.create_slot(4, 4);
        let va_list = fb.addr_of_slot(va_slot);
        fb.va_start(va_list);

        // 1. Read `var_i32` (align 4, size 4).
        let p0 = fb.load(va_list, TypeId::PTR, 4);
        let v_i32 = fb.load(p0, TypeId::I32, 4);
        let c4 = fb.const_int(TypeId::I32, 4);
        let p1 = fb.ptr_offset(p0, c4);
        fb.store(va_list, p1, 4);

        // 2. Read `var_i64` (align 8 -> `(p + 7) & !7`, size 8).
        let p1_cur = fb.load(va_list, TypeId::PTR, 4);
        let p1_int = fb.cast(Opcode::PtrToInt, p1_cur, TypeId::I32);
        let c7 = fb.const_int(TypeId::I32, 7);
        let cmask = fb.const_int(TypeId::I32, (!7u32) as u128);
        let p1_add = fb.add(p1_int, c7);
        let p1_al_i = fb.binop(Opcode::And, InstFlags::NONE, p1_add, cmask);
        let p1_al = fb.cast(Opcode::IntToPtr, p1_al_i, TypeId::PTR);
        let v_i64 = fb.load(p1_al, TypeId::I64, 8);
        let c8 = fb.const_int(TypeId::I32, 8);
        let p2 = fb.ptr_offset(p1_al, c8);
        fb.store(va_list, p2, 4);

        // 3. Read `var_f64` (align 8, already 8B-aligned, size 8).
        let p2_cur = fb.load(va_list, TypeId::PTR, 4);
        let v_f64 = fb.load(p2_cur, TypeId::F64, 8);

        let v_i64_lo = fb.cast(Opcode::Trunc, v_i64, TypeId::I32);
        let v_f64_i = fb.cast(Opcode::FPToSISat, v_f64, TypeId::I32);
        let s0 = fb.add(fixed, v_i32);
        let s1 = fb.add(s0, v_i64_lo);
        let total = fb.add(s1, v_f64_i);
        fb.ret(&[total]);
        fb.finish();
    }

    // Caller: `call_var_sum(fixed: i32, a: i32, b: i64, c: f64) -> i32`
    let f_caller = mb.declare_function(
        "call_var_sum",
        vec![TypeId::I32, TypeId::I32, TypeId::I64, TypeId::F64],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_caller);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let fixed = fb.param(0);
        let a = fb.param(1);
        let b = fb.param(2);
        let c = fb.param(3);
        let res = fb
            .call(f_callee, &[fixed, a, b, c], TypeId::I32, Some(1), None)
            .unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("variadic IR valid");
    let obj = compile_module(&module, false, OptLevel::Default).expect("compile variadic");

    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const r1 = instance.exports.call_var_sum(10, 20, 300n, 4000.0);
  const r2 = instance.exports.call_var_sum(1, 2, 3n, 4.0);
  console.log(`${r1},${r2}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let out = link_and_run(&rust_lld, &node, &obj, &[], "c_variadic", js);
    assert_eq!(out, "4330,10");
}

#[test]
fn strict_vector_fma_rounds_once_even_with_relaxed_simd() {
    for relaxed_simd in [false, true] {
        let target = target_with(WasmFeatures {
            simd128: true,
            relaxed_simd,
            ..WasmFeatures::baseline()
        });
        let mut mb = ModuleBuilder::new(target);
        for (name, scalar, vector, lane) in [
            ("single", TypeId::F32, TypeId::V128_F32, 3),
            ("double", TypeId::F64, TypeId::V256_F64, 3),
        ] {
            let f = mb.declare_function(name, vec![scalar; 3], vec![scalar], CallingConv::Wasm);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.vec_splat(fb.param(0), vector);
            let b = fb.vec_splat(fb.param(1), vector);
            let c = fb.vec_splat(fb.param(2), vector);
            let fused = fb.fma(a, b, c);
            let value = fb.vec_extract_lane(fused, lane);
            fb.ret(&[value]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let obj = compile_module(&module, false, OptLevel::Default).unwrap();
        let (Some(lld), Some(node)) = (discover_rust_lld(), discover_node()) else {
            eprintln!("SKIP execution requires rust-lld and Node");
            return;
        };
        // Supply exact results for two identities. A separate multiply
        // rounds 1 - eps² to 1 and overflows MAX * 2 to infinity.
        let js = r#"
const fs = require('fs');
let calls = 0;
function fused(a,b,c) {
  calls++;
  if (b === 2 && c === -a) return a;
  if (b !== 1-(a-1) || c !== -1) throw Error('bad arguments');
  return -((a-1)**2);
}
WebAssembly.instantiate(fs.readFileSync(process.argv[1]), {env:{fmaf:fused, fma:fused}})
.then(({instance}) => {
  const {single, double} = instance.exports;
  for (const [fn,e,max] of [[single,2**-23,(2-2**-23)*2**127], [double,2**-52,Number.MAX_VALUE]]) {
    if (fn(1+e,1-e,-1) !== -(e*e)) throw Error('lost fused result');
    if (fn(max,2,-max) !== max) throw Error('intermediate overflow');
  }
  console.log(calls);
}).catch(err => {console.error(err); process.exit(1);});
"#;
        assert_eq!(link_and_run(&lld, &node, &obj, &[], "strict_fma", js), "16");
    }
}
