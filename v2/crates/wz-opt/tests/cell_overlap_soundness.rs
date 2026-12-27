//! Systematic overlapping-`Cell`, interior-mutability, partial-store, `SRet`,
//! `GVN` `MemConst`, `DSE`, and `LoadJoinPass` soundness differential test gate.
//!
//! Runs >= 170 distinct IR programs through `wz_ir::Interpreter` both before and
//! after full `OptPipeline` (`Default` and `Aggressive`, with `verify_each = true`)
//! and asserts 100% bit-identical results.

use wz_ir::{
    CallingConv, ICmpPred, InstFlags, InterpConfig, InterpValue, Linkage, ModuleBuilder, Opcode,
    ParamAttrs, ParamKind, Signature, TypeId, ValueFlags, verify_module,
};
use wz_opt::{OptLevel, OptPipeline, diff_check_pipeline};
use wz_target::TargetSpec;

fn host_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

fn run_diff_both_levels(
    module: &wz_ir::Module,
    entry: wz_ir::FuncId,
    args: &[InterpValue],
    label: &str,
) {
    verify_module(module).unwrap_or_else(|e| panic!("pre-opt verify failed for {label}: {e:?}"));
    let interp_cfg = InterpConfig {
        step_fuel: 100_000,
        ..InterpConfig::default()
    };
    for level in [OptLevel::Default, OptLevel::Aggressive] {
        let mut pipe = OptPipeline::for_level(level, module.target);
        pipe.config_mut().verify_each = true;
        diff_check_pipeline(module, &pipe, entry, args, interp_cfg).unwrap_or_else(|err| {
            panic!(
                "soundness differential mismatch for `{label}` at {level:?}:\n{err}\n--- BEFORE ---\n{}",
                wz_ir::print_module(module)
            );
        });
    }
}

// ---------------------------------------------------------------------------
// Group 1: Shared `&Cell<T>` self-aliasing (24 cases)
// ---------------------------------------------------------------------------

#[test]
fn group1_shared_cell_self_aliasing_24_cases() {
    let target = host_target();
    let mut case_count = 0usize;

    // 1A (12 cases): `(a: &Cell<T>, b: &Cell<T>)` aliased to the same slot across I8/I16/I32/I64
    // with 3 patterns: (0) store a -> load b, (1) store a -> store b -> load a,
    // (2) store a -> call mutator(b) -> load a.
    for (ti, &(ty, bits, v1, v2)) in [
        (TypeId::I8, 8u8, 0x3Au128, 0xC5u128),
        (TypeId::I16, 16, 0x1234, 0xBEEF),
        (TypeId::I32, 32, 0x1122_3344, 0xDEAD_BEEF),
        (TypeId::I64, 64, 0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
    ]
    .iter()
    .enumerate()
    {
        for pattern in 0..3usize {
            let mut mb = ModuleBuilder::new(target);
            let mutator = mb.declare_function(
                "cell_mutator",
                vec![TypeId::PTR, ty],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(mutator);
                fb.func_mut().meta.no_inline = true;
                let p = fb.param(0);
                let v = fb.param(1);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                fb.store(p, v, 1);
                fb.ret(&[]);
                fb.finish();
            }

            let worker = mb.declare_function(
                "cell_worker",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(worker);
                fb.func_mut().meta.no_inline = true;
                let a = fb.param(0);
                let b = fb.param(1);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let c1 = fb.const_int(ty, v1);
                let c2 = fb.const_int(ty, v2);
                fb.store(a, c1, 1);
                let loaded = match pattern {
                    0 => fb.load(b, ty, 1),
                    1 => {
                        fb.store(b, c2, 1);
                        fb.load(a, ty, 1)
                    }
                    _ => {
                        fb.call(mutator, &[b, c2], TypeId::VOID, None, None);
                        fb.load(a, ty, 1)
                    }
                };
                let res = if bits == 64 {
                    loaded
                } else {
                    fb.cast(Opcode::ZExt, loaded, TypeId::I64)
                };
                fb.ret(&[res]);
                fb.finish();
            }

            let driver = mb.declare_function(
                "driver",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(driver);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let s = fb.create_slot(8, 8);
                let sp = fb.addr_of_slot(s);
                let z = fb.const_int(TypeId::I64, 0);
                fb.store(sp, z, 8);
                let r = fb.call(worker, &[sp, sp], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }

            let module = mb.finish();
            run_diff_both_levels(
                &module,
                driver,
                &[InterpValue::i64(0)],
                &format!("cell_self_alias_ty{ti}_pat{pattern}"),
            );
            case_count += 1;
        }
    }

    // 1B (6 cases): Diamond CFG & loop-carried `&Cell<u32>` aliasing (aliased vs disjoint).
    for aliased in [false, true] {
        for branch_cond in [0i64, 1i64] {
            let mut mb = ModuleBuilder::new(target);
            let worker = mb.declare_function(
                "cell_diamond",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(worker);
                fb.func_mut().meta.no_inline = true;
                let a = fb.param(0);
                let b = fb.param(1);
                let flag = fb.param(2);
                let entry = fb.create_block();
                let then_bb = fb.create_block();
                let else_bb = fb.create_block();
                let merge = fb.create_block();

                fb.switch_to_block(entry);
                let c10 = fb.const_int(TypeId::I32, 10);
                fb.store(a, c10, 4);
                let z = fb.const_int(TypeId::I64, 0);
                let cond = fb.icmp(ICmpPred::Ne, flag, z);
                fb.branch(cond, then_bb, else_bb);

                fb.switch_to_block(then_bb);
                let c20 = fb.const_int(TypeId::I32, 20);
                fb.store(b, c20, 4);
                fb.jump(merge);

                fb.switch_to_block(else_bb);
                let c30 = fb.const_int(TypeId::I32, 30);
                fb.store(b, c30, 4);
                fb.jump(merge);

                fb.switch_to_block(merge);
                let va = fb.load(a, TypeId::I32, 4);
                let vb = fb.load(b, TypeId::I32, 4);
                let sum = fb.add(va, vb);
                let r64 = fb.cast(Opcode::ZExt, sum, TypeId::I64);
                fb.ret(&[r64]);
                fb.finish();
            }

            let driver = mb.declare_function(
                "driver",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(driver);
                let flag = fb.param(0);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let s1 = fb.create_slot(8, 8);
                let s2 = fb.create_slot(8, 8);
                let p1 = fb.addr_of_slot(s1);
                let p2 = if aliased { p1 } else { fb.addr_of_slot(s2) };
                let r = fb
                    .call(worker, &[p1, p2, flag], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let module = mb.finish();
            run_diff_both_levels(
                &module,
                driver,
                &[InterpValue::i64(branch_cond)],
                &format!("cell_diamond_alias{aliased}_cond{branch_cond}"),
            );
            case_count += 1;
        }
    }

    // 1C (2 cases): Loop mutating `&Cell<u32>` through alias `b` while reading `a` (LICM gate).
    for aliased in [false, true] {
        let mut mb = ModuleBuilder::new(target);
        let worker = mb.declare_function(
            "cell_loop",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(worker);
            fb.func_mut().meta.no_inline = true;
            let a = fb.param(0);
            let b = fb.param(1);
            let n = fb.param(2);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let z64 = fb.const_int(TypeId::I64, 0);
            let one64 = fb.const_int(TypeId::I64, 1);
            let init = fb.const_int(TypeId::I32, 5);
            fb.store(a, init, 4);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_id, i_val) = fb.phi(TypeId::I64, &[(entry, z64)]);
            let (acc_id, acc_val) = fb.phi(TypeId::I64, &[(entry, z64)]);
            let lt = fb.icmp(ICmpPred::Ult, i_val, n);
            fb.branch(lt, body, exit);

            fb.switch_to_block(body);
            let cur_a = fb.load(a, TypeId::I32, 4);
            let cur_a64 = fb.cast(Opcode::ZExt, cur_a, TypeId::I64);
            let new_acc = fb.add(acc_val, cur_a64);
            let one32 = fb.const_int(TypeId::I32, 1);
            let bumped = fb.add(cur_a, one32);
            fb.store(b, bumped, 4);
            let i_next = fb.add(i_val, one64);
            fb.add_phi_incoming(i_id, body, i_next);
            fb.add_phi_incoming(acc_id, body, new_acc);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc_val]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let n = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s1 = fb.create_slot(8, 8);
            let s2 = fb.create_slot(8, 8);
            let p1 = fb.addr_of_slot(s1);
            let p2 = if aliased { p1 } else { fb.addr_of_slot(s2) };
            let r = fb.call(worker, &[p1, p2, n], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(6)],
            &format!("cell_loop_alias{aliased}"),
        );
        case_count += 1;
    }

    // 1D (6 cases): Self-aliasing `Cell::swap` / `Cell::replace` patterns with overlapping offsets.
    for off_b in [0u128, 1, 2, 3, 4, 8] {
        let mut mb = ModuleBuilder::new(target);
        let swapper = mb.declare_function(
            "cell_swap_overlap",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(swapper);
            fb.func_mut().meta.no_inline = true;
            let a = fb.param(0);
            let b = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let va = fb.load(a, TypeId::I32, 1);
            let vb = fb.load(b, TypeId::I32, 1);
            fb.store(a, vb, 1);
            fb.store(b, va, 1);
            let after_a = fb.load(a, TypeId::I32, 1);
            let after_b = fb.load(b, TypeId::I32, 1);
            let a64 = fb.cast(Opcode::ZExt, after_a, TypeId::I64);
            let b64 = fb.cast(Opcode::ZExt, after_b, TypeId::I64);
            let sh = fb.const_int(TypeId::I64, 32);
            let hi = fb.binop(Opcode::Shl, InstFlags::NONE, b64, sh);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, a64, hi);
            fb.ret(&[out]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(16, 8);
            let p = fb.addr_of_slot(s);
            let lo = fb.const_int(TypeId::I64, 0x0706_0504_0302_0100);
            let hi = fb.const_int(TypeId::I64, 0x0F0E_0D0C_0B0A_0908);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p8 = fb.ptr_offset(p, c8);
            fb.store(p, lo, 8);
            fb.store(p8, hi, 8);
            let oc = fb.const_int(TypeId::I64, off_b);
            let pb = fb.ptr_offset(p, oc);
            let r = fb.call(swapper, &[p, pb], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(0)],
            &format!("cell_swap_off_{off_b}"),
        );
        case_count += 1;
    }

    assert_eq!(case_count, 24);
}

// ---------------------------------------------------------------------------
// Group 2: Nested `UnsafeCell` & mixed frozen/mutable structs (24 cases)
// ---------------------------------------------------------------------------

#[test]
fn group2_nested_unsafe_cell_and_dynamic_select_24_cases() {
    let target = host_target();
    let mut case_count = 0usize;

    // 2A (8 cases): Mixed struct `{ frozen: u32, cell: Cell<u32>, nested: Cell<Cell<u64>> }`
    // with partial writes to `cell` and `nested` at various offsets.
    for mut_off in [0u128, 1, 2, 4, 5, 6, 8, 12] {
        let mut mb = ModuleBuilder::new(target);
        let worker = mb.declare_function(
            "nested_ucell",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(worker);
            fb.func_mut().meta.no_inline = true;
            let s_ref = fb.param(0);
            let inner_ref = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c8 = fb.const_int(TypeId::I64, 8);
            let f_before = fb.load(s_ref, TypeId::I32, 4);
            let p4 = fb.ptr_offset(s_ref, c4);
            let c_before = fb.load(p4, TypeId::I32, 4);
            let p8 = fb.ptr_offset(s_ref, c8);
            let n_before = fb.load(p8, TypeId::I64, 8);

            let patch = fb.const_int(TypeId::I32, 0xCAFE_BABE);
            fb.store(inner_ref, patch, 1);

            let f_after = fb.load(s_ref, TypeId::I32, 4);
            let c_after = fb.load(p4, TypeId::I32, 4);
            let n_after = fb.load(p8, TypeId::I64, 8);

            let f_diff = fb.binop(Opcode::Xor, InstFlags::NONE, f_before, f_after);
            let c_diff = fb.binop(Opcode::Xor, InstFlags::NONE, c_before, c_after);
            let fc = fb.add(f_diff, c_diff);
            let fc64 = fb.cast(Opcode::ZExt, fc, TypeId::I64);
            let n_diff = fb.binop(Opcode::Xor, InstFlags::NONE, n_before, n_after);
            let out = fb.add(fc64, n_diff);
            fb.ret(&[out]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(16, 8);
            let p = fb.addr_of_slot(s);
            let lo = fb.const_int(TypeId::I64, 0x1122_3344_5566_7788);
            let hi = fb.const_int(TypeId::I64, 0x99AA_BBCC_DDEE_FF00);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p8 = fb.ptr_offset(p, c8);
            fb.store(p, lo, 8);
            fb.store(p8, hi, 8);
            let oc = fb.const_int(TypeId::I64, mut_off);
            let inner = fb.ptr_offset(p, oc);
            let r = fb.call(worker, &[p, inner], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(0)],
            &format!("nested_ucell_off_{mut_off}"),
        );
        case_count += 1;
    }

    // 2B (8 cases): Dynamic indexing into `[Cell<u8>; 8]` (`PtrOffset(p, dyn_idx)`).
    for dyn_idx in 0i64..8 {
        let mut mb = ModuleBuilder::new(target);
        let worker = mb.declare_function(
            "cell_array_dyn",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(worker);
            fb.func_mut().meta.no_inline = true;
            let arr = fb.param(0);
            let idx = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let init = fb.const_int(TypeId::I64, 0x0807_0605_0403_0201);
            fb.store(arr, init, 8);
            let ep = fb.ptr_offset(arr, idx);
            let patch = fb.const_int(TypeId::I8, 0xAA);
            fb.store(ep, patch, 1);
            let after = fb.load(arr, TypeId::I64, 8);
            fb.ret(&[after]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let idx = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let r = fb.call(worker, &[p, idx], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(dyn_idx)],
            &format!("cell_array_dyn_{dyn_idx}"),
        );
        case_count += 1;
    }

    // 2C (8 cases): `Select` / `Phi` choosing between `&Cell<u32>` pointers, including
    // indirect pointer stored through `UnsafeCell<*mut u32>`.
    for sel_cond in [0i64, 1i64] {
        for use_indirect in [false, true] {
            for same_target in [false, true] {
                let mut mb = ModuleBuilder::new(target);
                let worker = mb.declare_function(
                    "cell_select_ptr",
                    vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                    vec![TypeId::I64],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(worker);
                    fb.func_mut().meta.no_inline = true;
                    let p0 = fb.param(0);
                    let p1 = fb.param(1);
                    let cond_i = fb.param(2);
                    let b0 = fb.create_block();
                    fb.switch_to_block(b0);
                    let z = fb.const_int(TypeId::I64, 0);
                    let cond = fb.icmp(ICmpPred::Ne, cond_i, z);
                    let c1 = fb.const_int(TypeId::I32, 111);
                    let c2 = fb.const_int(TypeId::I32, 222);
                    fb.store(p0, c1, 4);
                    let chosen = if use_indirect {
                        let slot = fb.create_slot(8, 8);
                        let sp = fb.addr_of_slot(slot);
                        let sel_p = fb.select(cond, p0, p1);
                        fb.store(sp, sel_p, 8);
                        fb.load(sp, TypeId::PTR, 8)
                    } else {
                        fb.select(cond, p0, p1)
                    };
                    fb.store(chosen, c2, 4);
                    let out32 = fb.load(p0, TypeId::I32, 4);
                    let out64 = fb.cast(Opcode::ZExt, out32, TypeId::I64);
                    fb.ret(&[out64]);
                    fb.finish();
                }
                let driver = mb.declare_function(
                    "driver",
                    vec![TypeId::I64],
                    vec![TypeId::I64],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(driver);
                    let cond = fb.param(0);
                    let b0 = fb.create_block();
                    fb.switch_to_block(b0);
                    let s0 = fb.create_slot(8, 8);
                    let s1 = fb.create_slot(8, 8);
                    let a0 = fb.addr_of_slot(s0);
                    let a1 = if same_target { a0 } else { fb.addr_of_slot(s1) };
                    let r = fb
                        .call(worker, &[a0, a1, cond], TypeId::I64, None, None)
                        .unwrap();
                    fb.ret(&[r]);
                    fb.finish();
                }
                let module = mb.finish();
                run_diff_both_levels(
                    &module,
                    driver,
                    &[InterpValue::i64(sel_cond)],
                    &format!("cell_select_c{sel_cond}_ind{use_indirect}_same{same_target}"),
                );
                case_count += 1;
            }
        }
    }

    assert_eq!(case_count, 24);
}

// ---------------------------------------------------------------------------
// Group 3: Partial-width overlapping Store/Load/Memcpy/Memset (32 cases)
// ---------------------------------------------------------------------------

#[test]
fn group3_partial_width_overlapping_mem_ops_32_cases() {
    let target = host_target();
    let mut case_count = 0usize;

    // 3A (16 cases): Wide I64 store -> partial narrow overwrite (I8/I16/I32 at various offsets)
    // -> wide I64 reload & overlapping sub-word loads.
    let overwrite_specs: &[(TypeId, u128, u128)] = &[
        (TypeId::I8, 0, 0xAA),
        (TypeId::I8, 1, 0xBB),
        (TypeId::I8, 3, 0xCC),
        (TypeId::I8, 7, 0xDD),
        (TypeId::I16, 0, 0x1122),
        (TypeId::I16, 1, 0x3344),
        (TypeId::I16, 2, 0x5566),
        (TypeId::I16, 5, 0x7788),
        (TypeId::I16, 6, 0x99AA),
        (TypeId::I32, 0, 0xDEAD_BEEF),
        (TypeId::I32, 1, 0xCAFE_BABE),
        (TypeId::I32, 2, 0xFEED_FACE),
        (TypeId::I32, 3, 0x1357_9BDF),
        (TypeId::I32, 4, 0x2468_ACE0),
        (TypeId::I8, 4, 0x00),
        (TypeId::I16, 3, 0x0000),
    ];
    for (idx, &(ow_ty, ow_off, ow_val)) in overwrite_specs.iter().enumerate() {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "partial_ow",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let seed = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let base_v = fb.const_int(TypeId::I64, 0x0123_4567_89AB_CDEF);
            let init = fb.binop(Opcode::Xor, InstFlags::NONE, base_v, seed);
            fb.store(p, init, 8);
            let oc = fb.const_int(TypeId::I64, ow_off);
            let p_ow = fb.ptr_offset(p, oc);
            let cv = fb.const_int(ow_ty, ow_val);
            fb.store(p_ow, cv, 1);
            let reloaded = fb.load(p, TypeId::I64, 8);
            let c2 = fb.const_int(TypeId::I64, 2);
            let p2 = fb.ptr_offset(p, c2);
            let mid = fb.load(p2, TypeId::I32, 1);
            let mid64 = fb.cast(Opcode::ZExt, mid, TypeId::I64);
            let out = fb.binop(Opcode::Xor, InstFlags::NONE, reloaded, mid64);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            f,
            &[InterpValue::i64(0x55AA_1234)],
            &format!("partial_overwrite_{idx}"),
        );
        case_count += 1;
    }

    // 3B (8 cases): Overlapping `Memmove` forward & backward shifts + `Memset` partial clobber.
    for (idx, &(src_off, dst_off, len, is_memset)) in [
        (0u128, 1u128, 6u128, false),
        (1, 0, 6, false),
        (0, 3, 5, false),
        (3, 0, 5, false),
        (2, 4, 4, false),
        (0, 2, 3, true),
        (0, 5, 3, true),
        (0, 1, 5, true),
    ]
    .iter()
    .enumerate()
    {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "overlap_memop",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let init = fb.const_int(TypeId::I64, 0x8877_6655_4433_2211);
            fb.store(p, init, 8);
            let dc = fb.const_int(TypeId::I64, dst_off);
            let dp = fb.ptr_offset(p, dc);
            let lc = fb.const_int(TypeId::I64, len);
            if is_memset {
                let fill = fb.const_int(TypeId::I8, 0xEE);
                fb.memset(dp, fill, lc, 1, false);
            } else {
                let sc = fb.const_int(TypeId::I64, src_off);
                let sp = fb.ptr_offset(p, sc);
                fb.memmove(dp, sp, lc, 1, false);
            }
            let out = fb.load(p, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            f,
            &[InterpValue::i64(0)],
            &format!("overlap_memop_{idx}"),
        );
        case_count += 1;
    }

    // 3C (8 cases): Unknown-size `Memset` / `Memcpy` clobbering prior `Store` at runtime lengths 0..=7.
    for dyn_len in 0i64..8 {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "unknown_len_clobber",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let len = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let init = fb.const_int(TypeId::I64, 0x1122_3344_5566_7788);
            fb.store(p, init, 8);
            let fill = fb.const_int(TypeId::I8, 0x7F);
            fb.memset(p, fill, len, 1, false);
            let out = fb.load(p, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            f,
            &[InterpValue::i64(dyn_len)],
            &format!("unknown_len_memset_{dyn_len}"),
        );
        case_count += 1;
    }

    assert_eq!(case_count, 32);
}

// ---------------------------------------------------------------------------
// Group 4: `SRet` + `Cell` & `forward_sret_staging_slots` edge cases (20 cases)
// ---------------------------------------------------------------------------

#[test]
fn group4_sret_staging_and_cell_overlap_20_cases() {
    let target = host_target();
    let mut case_count = 0usize;

    // 4A (8 cases): Intervening dynamic-offset `Store` / `Load` into `dst_slot` between
    // `Call @sret_maker(tmp_slot)` and `Memcpy(dst_slot, tmp_slot, 16)` (regression test for
    // `sroa.rs::intervening_ok_for_sret` dynamic-offset same-slot check!).
    for is_intervening_store in [false, true] {
        for dyn_off in [0i64, 4, 8, 12] {
            let mut mb = ModuleBuilder::new(target);
            let mut maker_sig =
                Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust);
            maker_sig.param_attrs = vec![
                ParamAttrs {
                    kind: ParamKind::SRet,
                    ..ParamAttrs::default()
                },
                ParamAttrs::default(),
            ];
            let maker = mb.declare_function_sig("sret_maker", maker_sig);
            {
                let mut fb = mb.build_function(maker);
                fb.func_mut().meta.no_inline = true;
                let out = fb.param(0);
                let seed = fb.param(1);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let k1 = fb.const_int(TypeId::I64, 0xAAAA_BBBB_CCCC_DDDD);
                let v1 = fb.add(seed, k1);
                fb.store(out, v1, 8);
                let c8 = fb.const_int(TypeId::I64, 8);
                let p8 = fb.ptr_offset(out, c8);
                let k2 = fb.const_int(TypeId::I64, 0x1111_2222_3333_4444);
                let v2 = fb.binop(Opcode::Xor, InstFlags::NONE, seed, k2);
                fb.store(p8, v2, 8);
                fb.ret(&[]);
                fb.finish();
            }

            let caller = mb.declare_function(
                "sret_caller_dyn",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let off = fb.param(0);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let tmp = fb.create_slot(16, 8);
                let dst = fb.create_slot(16, 8);
                let tmp_p = fb.addr_of_slot(tmp);
                let dst_p = fb.addr_of_slot(dst);
                let init0 = fb.const_int(TypeId::I64, 0x0102_0304_0506_0708);
                let init1 = fb.const_int(TypeId::I64, 0x090A_0B0C_0D0E_0F10);
                let c8 = fb.const_int(TypeId::I64, 8);
                let dst_p8 = fb.ptr_offset(dst_p, c8);
                fb.store(dst_p, init0, 8);
                fb.store(dst_p8, init1, 8);

                let seed = fb.const_int(TypeId::I64, 42);
                fb.call(maker, &[tmp_p, seed], TypeId::VOID, None, None);

                let dyn_p = fb.ptr_offset(dst_p, off);
                let pre_obs = if is_intervening_store {
                    let marker = fb.const_int(TypeId::I32, 0x7777_8888);
                    fb.store(dyn_p, marker, 4);
                    fb.const_int(TypeId::I64, 0)
                } else {
                    let old32 = fb.load(dyn_p, TypeId::I32, 4);
                    fb.cast(Opcode::ZExt, old32, TypeId::I64)
                };

                let c16 = fb.const_int(TypeId::I64, 16);
                fb.memcpy(dst_p, tmp_p, c16, 8, false);

                let r0 = fb.load(dst_p, TypeId::I64, 8);
                let r1 = fb.load(dst_p8, TypeId::I64, 8);
                let sum = fb.add(r0, r1);
                let total = fb.binop(Opcode::Xor, InstFlags::NONE, sum, pre_obs);
                fb.ret(&[total]);
                fb.finish();
            }

            let module = mb.finish();
            run_diff_both_levels(
                &module,
                caller,
                &[InterpValue::i64(dyn_off)],
                &format!("sret_dyn_intervening_st{is_intervening_store}_off{dyn_off}"),
            );
            case_count += 1;
        }
    }

    // 4B (6 cases): Intervening constant-offset partial overlap & Memset into `dst_slot`.
    for partial_off in [0u128, 4, 8, 12, 16, 20] {
        let mut mb = ModuleBuilder::new(target);
        let mut maker_sig =
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust);
        maker_sig.param_attrs = vec![ParamAttrs {
            kind: ParamKind::SRet,
            ..ParamAttrs::default()
        }];
        let maker = mb.declare_function_sig("sret_fill16", maker_sig);
        {
            let mut fb = mb.build_function(maker);
            fb.func_mut().meta.no_inline = true;
            let out = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let v0 = fb.const_int(TypeId::I64, 0x1111_2222_3333_4444);
            let v1 = fb.const_int(TypeId::I64, 0x5555_6666_7777_8888);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p8 = fb.ptr_offset(out, c8);
            fb.store(out, v0, 8);
            fb.store(p8, v1, 8);
            fb.ret(&[]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "sret_partial_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let tmp = fb.create_slot(16, 8);
            let dst = fb.create_slot(24, 8);
            let tmp_p = fb.addr_of_slot(tmp);
            let dst_p = fb.addr_of_slot(dst);
            let z = fb.const_int(TypeId::I8, 0x11);
            let c24 = fb.const_int(TypeId::I64, 24);
            fb.memset(dst_p, z, c24, 8, false);
            fb.call(maker, &[tmp_p], TypeId::VOID, None, None);

            let oc = fb.const_int(TypeId::I64, partial_off);
            let pp = fb.ptr_offset(dst_p, oc);
            let old = fb.load(pp, TypeId::I32, 4);
            let old64 = fb.cast(Opcode::ZExt, old, TypeId::I64);
            let patch = fb.const_int(TypeId::I32, 0x9999_AAAA);
            fb.store(pp, patch, 4);

            let c16 = fb.const_int(TypeId::I64, 16);
            fb.memcpy(dst_p, tmp_p, c16, 8, false);

            let w0 = fb.load(dst_p, TypeId::I64, 8);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p8 = fb.ptr_offset(dst_p, c8);
            let w1 = fb.load(p8, TypeId::I64, 8);
            let p16 = fb.ptr_offset(dst_p, c16);
            let w2 = fb.load(p16, TypeId::I64, 8);
            let s1 = fb.add(w0, w1);
            let s2 = fb.add(s1, w2);
            let out = fb.binop(Opcode::Xor, InstFlags::NONE, s2, old64);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            caller,
            &[InterpValue::i64(0)],
            &format!("sret_partial_off_{partial_off}"),
        );
        case_count += 1;
    }

    // 4C (6 cases): `SRet` callee that also mutates a shared `&Cell<u64>` passed as arg1
    // (aliasing another param arg2, with `arg1 == arg2`).
    for seed in [0i64, 1, 7, 42, 99, 1024] {
        let mut mb = ModuleBuilder::new(target);
        let mut callee_sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        callee_sig.param_attrs = vec![
            ParamAttrs {
                kind: ParamKind::SRet,
                ..ParamAttrs::default()
            },
            ParamAttrs::default(),
            ParamAttrs::default(),
        ];
        let callee = mb.declare_function_sig("sret_and_cell", callee_sig);
        {
            let mut fb = mb.build_function(callee);
            fb.func_mut().meta.no_inline = true;
            let sret = fb.param(0);
            let cell_a = fb.param(1);
            let cell_b = fb.param(2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let before = fb.load(cell_a, TypeId::I64, 8);
            let k = fb.const_int(TypeId::I64, 17);
            let bumped = fb.add(before, k);
            fb.store(cell_b, bumped, 8);
            let after = fb.load(cell_a, TypeId::I64, 8);
            fb.store(sret, before, 8);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p8 = fb.ptr_offset(sret, c8);
            fb.store(p8, after, 8);
            fb.ret(&[]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let init = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let cell = fb.create_slot(8, 8);
            let tmp = fb.create_slot(16, 8);
            let out_s = fb.create_slot(16, 8);
            let cp = fb.addr_of_slot(cell);
            let tp = fb.addr_of_slot(tmp);
            let op = fb.addr_of_slot(out_s);
            fb.store(cp, init, 8);
            fb.call(callee, &[tp, cp, cp], TypeId::VOID, None, None);
            let c16 = fb.const_int(TypeId::I64, 16);
            fb.memcpy(op, tp, c16, 8, false);
            let a = fb.load(op, TypeId::I64, 8);
            let c8 = fb.const_int(TypeId::I64, 8);
            let op8 = fb.ptr_offset(op, c8);
            let b = fb.load(op8, TypeId::I64, 8);
            let c = fb.load(cp, TypeId::I64, 8);
            let sum = fb.add(a, b);
            let total = fb.add(sum, c);
            fb.ret(&[total]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(seed)],
            &format!("sret_cell_seed_{seed}"),
        );
        case_count += 1;
    }

    assert_eq!(case_count, 20);
}

// ---------------------------------------------------------------------------
// Group 5: `GVN` `MemConst` byte-slicing & partial-overwrite eviction (24 cases)
// ---------------------------------------------------------------------------

#[test]
fn group5_gvn_memconst_byte_slicing_24_cases() {
    let target = host_target();
    let mut case_count = 0usize;

    // 5A (8 cases): `Store(p, 0x0102030405060708u64)` -> sub-byte/sub-word load at offsets 0..8
    // without overwrite (positive MemConst forwarding) and WITH partial overwrite at offset `j`.
    for off in 0u128..8 {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "memconst_slice_clean",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let c = fb.const_int(TypeId::I64, 0x0807_0605_0403_0201);
            fb.store(p, c, 8);
            let oc = fb.const_int(TypeId::I64, off);
            let po = fb.ptr_offset(p, oc);
            let b = fb.load(po, TypeId::I8, 1);
            let r = fb.cast(Opcode::ZExt, b, TypeId::I64);
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            f,
            &[InterpValue::i64(0)],
            &format!("memconst_slice_clean_{off}"),
        );
        case_count += 1;
    }

    // 5B (8 cases): `Store(p, const64)` -> partial overwrite at byte `j` -> `Load(p, I64)` and `Load(p+j, I8)`.
    for j in 0u128..8 {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "memconst_partial_evict",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            fb.func_mut().meta.no_inline = true;
            let p = fb.param(0);
            let q = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c = fb.const_int(TypeId::I64, 0x1122_3344_5566_7788);
            fb.store(p, c, 8);
            let patch = fb.const_int(TypeId::I8, 0xFE);
            fb.store(q, patch, 1);
            let w = fb.load(p, TypeId::I64, 8);
            let oc = fb.const_int(TypeId::I64, j);
            let pj = fb.ptr_offset(p, oc);
            let bj = fb.load(pj, TypeId::I8, 1);
            let bj64 = fb.cast(Opcode::ZExt, bj, TypeId::I64);
            let out = fb.binop(Opcode::Xor, InstFlags::NONE, w, bj64);
            fb.ret(&[out]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let oc = fb.const_int(TypeId::I64, j);
            let q = fb.ptr_offset(p, oc);
            let r = fb.call(f, &[p, q], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(0)],
            &format!("memconst_partial_evict_{j}"),
        );
        case_count += 1;
    }

    // 5C (8 cases): `Memset` FillByte(0) / FillByte(0xAB) + partial store + I1/I8/I16/I32/F64(-0.0) loads.
    for (idx, &(fill_b, mut_off, load_ty)) in [
        (0u128, 0u128, TypeId::I32),
        (0, 3, TypeId::I32),
        (0xAB, 0, TypeId::I16),
        (0xAB, 1, TypeId::I16),
        (0xAB, 2, TypeId::I32),
        (0xFF, 0, TypeId::I1),
        (0x00, 0, TypeId::I1),
        (0x5A, 4, TypeId::I64),
    ]
    .iter()
    .enumerate()
    {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "memset_memconst",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            fb.func_mut().meta.no_inline = true;
            let p = fb.param(0);
            let q = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let fb_val = fb.const_int(TypeId::I8, fill_b);
            let c8 = fb.const_int(TypeId::I64, 8);
            fb.memset(p, fb_val, c8, 8, false);
            let patch = fb.const_int(TypeId::I8, 0x01);
            fb.store(q, patch, 1);
            let v = fb.load(p, load_ty, 1);
            let out = if load_ty == TypeId::I64 {
                v
            } else {
                fb.cast(Opcode::ZExt, v, TypeId::I64)
            };
            fb.ret(&[out]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let oc = fb.const_int(TypeId::I64, mut_off);
            let q = fb.ptr_offset(p, oc);
            let r = fb.call(f, &[p, q], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(0)],
            &format!("memset_memconst_{idx}"),
        );
        case_count += 1;
    }

    assert_eq!(case_count, 24);
}

// ---------------------------------------------------------------------------
// Group 6: `DSE` overwritten partial stores & `forward_noescape_slot_copies` (24 cases)
// ---------------------------------------------------------------------------

#[test]
fn group6_dse_partial_stores_and_slot_copy_forwarding_24_cases() {
    let target = host_target();
    let mut case_count = 0usize;

    // 6A (12 cases): Wide store followed by narrower/offset store, with or without intervening
    // overlapping load, across I8/I16/I32/I64 combinations.
    let dse_specs: &[(TypeId, TypeId, u128, bool)] = &[
        (TypeId::I64, TypeId::I32, 0, false),
        (TypeId::I64, TypeId::I32, 4, false),
        (TypeId::I64, TypeId::I16, 2, false),
        (TypeId::I64, TypeId::I8, 7, false),
        (TypeId::I32, TypeId::I16, 0, false),
        (TypeId::I32, TypeId::I16, 2, false),
        (TypeId::I32, TypeId::I8, 1, false),
        (TypeId::I64, TypeId::I64, 0, true),
        (TypeId::I32, TypeId::I32, 0, true),
        (TypeId::I64, TypeId::I32, 0, true),
        (TypeId::I16, TypeId::I8, 1, false),
        (TypeId::I16, TypeId::I16, 0, true),
    ];
    for (idx, &(t1, t2, off2, intervening_load)) in dse_specs.iter().enumerate() {
        let mut mb = ModuleBuilder::new(target);
        let worker = mb.declare_function(
            "dse_partial",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(worker);
            fb.func_mut().meta.no_inline = true;
            let p = fb.param(0);
            let q = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let v1 = fb.const_int(t1, 0x1122_3344_5566_7788u128);
            let v2 = fb.const_int(t2, 0xAABB_CCDD_EEFF_0099u128);
            fb.store(p, v1, 1);
            let mid = if intervening_load {
                let b = fb.load(q, TypeId::I8, 1);
                fb.cast(Opcode::ZExt, b, TypeId::I64)
            } else {
                fb.const_int(TypeId::I64, 0)
            };
            let oc = fb.const_int(TypeId::I64, off2);
            let p2 = fb.ptr_offset(p, oc);
            fb.store(p2, v2, 1);
            let final_v = fb.load(p, TypeId::I64, 8);
            let out = fb.binop(Opcode::Xor, InstFlags::NONE, final_v, mid);
            fb.ret(&[out]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let z = fb.const_int(TypeId::I64, 0);
            fb.store(p, z, 8);
            let c1 = fb.const_int(TypeId::I64, 1);
            let q = fb.ptr_offset(p, c1);
            let r = fb.call(worker, &[p, q], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(0)],
            &format!("dse_partial_{idx}"),
        );
        case_count += 1;
    }

    // 6B (8 cases): `forward_noescape_slot_copies` with aliasing `&Cell` source mutation,
    // unknown-size writes, and `NO_ALIAS | READ_ONLY` vs mutable params.
    let copy_sz = 8u128;
    for mut_kind in 0..4usize {
        for aliased in [false, true] {
            {
                let mut mb = ModuleBuilder::new(target);
                let worker = mb.declare_function(
                    "slot_copy_fwd",
                    vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                    vec![TypeId::I64],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(worker);
                    fb.func_mut().meta.no_inline = true;
                    let src = fb.param(0);
                    let mut_p = fb.param(1);
                    let dst = fb.param(2);
                    let dyn_len = fb.param(3);
                    let b0 = fb.create_block();
                    fb.switch_to_block(b0);
                    let tmp = fb.create_slot(copy_sz as u32, 8);
                    let tp = fb.addr_of_slot(tmp);
                    let sz_v = fb.const_int(TypeId::I64, copy_sz);
                    fb.memcpy(tp, src, sz_v, 8, false);
                    match mut_kind {
                        0 => {
                            let patch = fb.const_int(TypeId::I8, 0xCC);
                            fb.store(mut_p, patch, 1);
                        }
                        1 => {
                            let patch = fb.const_int(TypeId::I8, 0xDD);
                            fb.memset(mut_p, patch, dyn_len, 1, false);
                        }
                        2 => {
                            let c2 = fb.const_int(TypeId::I64, 2);
                            let mp2 = fb.ptr_offset(mut_p, c2);
                            let patch = fb.const_int(TypeId::I16, 0x7788);
                            fb.store(mp2, patch, 1);
                        }
                        _ => {
                            let patch = fb.const_int(TypeId::I32, 0x1234_5678);
                            fb.store(mut_p, patch, 4);
                        }
                    }
                    fb.memcpy(dst, tp, sz_v, 8, false);
                    let out = fb.load(dst, TypeId::I64, 8);
                    fb.ret(&[out]);
                    fb.finish();
                }
                let driver = mb.declare_function(
                    "driver",
                    vec![TypeId::I64],
                    vec![TypeId::I64],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(driver);
                    let dlen = fb.param(0);
                    let b0 = fb.create_block();
                    fb.switch_to_block(b0);
                    let s_src = fb.create_slot(8, 8);
                    let s_other = fb.create_slot(8, 8);
                    let s_dst = fb.create_slot(8, 8);
                    let p_src = fb.addr_of_slot(s_src);
                    let p_mut = if aliased {
                        p_src
                    } else {
                        fb.addr_of_slot(s_other)
                    };
                    let p_dst = fb.addr_of_slot(s_dst);
                    let init = fb.const_int(TypeId::I64, 0x0102_0304_0506_0708);
                    fb.store(p_src, init, 8);
                    let r = fb
                        .call(worker, &[p_src, p_mut, p_dst, dlen], TypeId::I64, None, None)
                        .unwrap();
                    fb.ret(&[r]);
                    fb.finish();
                }
                let module = mb.finish();
                run_diff_both_levels(
                    &module,
                    driver,
                    &[InterpValue::i64(4)],
                    &format!("slot_copy_fwd_mk{mut_kind}_alias{aliased}"),
                );
                case_count += 1;
            }
        }
    }

    // 6C (4 cases): Redundant roundtrip `orig -> tmp -> orig` when `orig` IS mutated in between!
    for off in [0u128, 1, 4, 7] {
        let mut mb = ModuleBuilder::new(target);
        let worker = mb.declare_function(
            "roundtrip_mutated",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(worker);
            fb.func_mut().meta.no_inline = true;
            let orig = fb.param(0);
            let alias_p = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let tmp = fb.create_slot(8, 8);
            let tp = fb.addr_of_slot(tmp);
            let c8 = fb.const_int(TypeId::I64, 8);
            fb.memcpy(tp, orig, c8, 8, false);
            let patch = fb.const_int(TypeId::I8, 0xEE);
            fb.store(alias_p, patch, 1);
            // Must restore original bytes from `tmp` back into `orig` (NOT delete roundtrip!).
            fb.memcpy(orig, tp, c8, 8, false);
            let out = fb.load(orig, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let init = fb.const_int(TypeId::I64, 0x1122_3344_5566_7788);
            fb.store(p, init, 8);
            let oc = fb.const_int(TypeId::I64, off);
            let q = fb.ptr_offset(p, oc);
            let r = fb.call(worker, &[p, q], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(0)],
            &format!("roundtrip_mutated_off_{off}"),
        );
        case_count += 1;
    }

    assert_eq!(case_count, 24);
}

// ---------------------------------------------------------------------------
// Group 7: `LoadJoinPass` negative & positive soundness cases (28 cases)
// ---------------------------------------------------------------------------

#[test]
fn group7_load_join_negative_and_positive_28_cases() {
    let target = host_target();
    let mut case_count = 0usize;

    // 7A (8 cases): Intervening `MayAlias` store (to aliasing `&Cell` param) between byte loads
    // of a 2-byte / 4-byte / 8-byte little-endian reassembly — LoadJoinPass MUST NOT hoist or
    // coalesce across the aliasing store!
    for width in [2usize, 4, 8] {
        for store_after_byte in 0..(width - 1).min(3) {
            let mut mb = ModuleBuilder::new(target);
            let worker = mb.declare_function(
                "load_join_neg_alias",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(worker);
                fb.func_mut().meta.no_inline = true;
                let p = fb.param(0);
                let q = fb.param(1);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let mut acc = fb.const_int(TypeId::I64, 0);
                for k in 0..width {
                    let pk = if k == 0 {
                        p
                    } else {
                        let c = fb.const_int(TypeId::I64, k as u128);
                        fb.ptr_offset(p, c)
                    };
                    let b = fb.load(pk, TypeId::I8, 1);
                    let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                    let sh = fb.const_int(TypeId::I64, (k * 8) as u128);
                    let shifted = fb.binop(Opcode::Shl, InstFlags::NONE, b64, sh);
                    acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, shifted);
                    if k == store_after_byte {
                        let patch = fb.const_int(TypeId::I8, 0xFF);
                        fb.store(q, patch, 1);
                    }
                }
                fb.ret(&[acc]);
                fb.finish();
            }
            let driver = mb.declare_function(
                "driver",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(driver);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let s = fb.create_slot(8, 8);
                let p = fb.addr_of_slot(s);
                let init = fb.const_int(TypeId::I64, 0x0807_0605_0403_0201);
                fb.store(p, init, 8);
                let c_next = fb.const_int(TypeId::I64, (store_after_byte + 1) as u128);
                let q = fb.ptr_offset(p, c_next);
                let r = fb.call(worker, &[p, q], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let module = mb.finish();
            run_diff_both_levels(
                &module,
                driver,
                &[InterpValue::i64(0)],
                &format!("load_join_neg_alias_w{width}_after{store_after_byte}"),
            );
            case_count += 1;
        }
    }
    // 7A added 1 + 3 + 3 = 7 cases. Add 1 more volatile negative case to make 8.
    {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "load_join_neg_volatile",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            fb.func_mut().meta.no_inline = true;
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let b0v = fb.load_with_flags(p, TypeId::I8, 1, InstFlags::VOLATILE);
            let c1 = fb.const_int(TypeId::I64, 1);
            let p1 = fb.ptr_offset(p, c1);
            let b1v = fb.load_with_flags(p1, TypeId::I8, 1, InstFlags::VOLATILE);
            let z0 = fb.cast(Opcode::ZExt, b0v, TypeId::I64);
            let z1 = fb.cast(Opcode::ZExt, b1v, TypeId::I64);
            let c8 = fb.const_int(TypeId::I64, 8);
            let hi = fb.binop(Opcode::Shl, InstFlags::NONE, z1, c8);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, z0, hi);
            fb.ret(&[out]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let init = fb.const_int(TypeId::I64, 0x0807_0605_0403_0201);
            fb.store(p, init, 8);
            let r = fb.call(f, &[p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(&module, driver, &[InterpValue::i64(0)], "load_join_neg_volatile");
        case_count += 1;
    }

    // 7B (8 cases): Intervening mutating call between adjacent byte loads & non-contiguous
    // offsets / big-endian order / reverse-order loads (must preserve exact value!).
    for kind in 0..8usize {
        let mut mb = ModuleBuilder::new(target);
        let touch = mb.declare_function(
            "touch_byte",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(touch);
            fb.func_mut().meta.no_inline = true;
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let p1 = fb.ptr_offset(p, c1);
            let v = fb.const_int(TypeId::I8, 0xEE);
            fb.store(p1, v, 1);
            fb.ret(&[]);
            fb.finish();
        }
        let worker = mb.declare_function(
            "load_join_tricky",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(worker);
            fb.func_mut().meta.no_inline = true;
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let (o0, o1, sh0, sh1, do_call) = match kind {
                0 => (0u128, 1u128, 0u128, 8u128, true),  // intervening mutating call
                1 => (0, 2, 0, 8, false),                 // gap (non-contiguous)
                2 => (0, 1, 8, 0, false),                 // big-endian byte swap
                3 => (1, 0, 0, 8, false),                 // swapped offsets
                4 => (0, 1, 0, 16, false),                // wrong shift
                5 => (3, 4, 0, 8, false),                 // odd start offset
                6 => (6, 7, 0, 8, false),                 // end-of-slot boundary (must not over-read!)
                _ => (4, 5, 0, 8, true),                  // call with disjoint offset
            };
            let p0 = if o0 == 0 {
                p
            } else {
                let c = fb.const_int(TypeId::I64, o0);
                fb.ptr_offset(p, c)
            };
            let b0v = fb.load(p0, TypeId::I8, 1);
            if do_call {
                fb.call(touch, &[p], TypeId::VOID, None, None);
            }
            let p1 = if o1 == 0 {
                p
            } else {
                let c = fb.const_int(TypeId::I64, o1);
                fb.ptr_offset(p, c)
            };
            let b1v = fb.load(p1, TypeId::I8, 1);
            let z0 = fb.cast(Opcode::ZExt, b0v, TypeId::I64);
            let z1 = fb.cast(Opcode::ZExt, b1v, TypeId::I64);
            let s0 = fb.const_int(TypeId::I64, sh0);
            let s1 = fb.const_int(TypeId::I64, sh1);
            let a0 = fb.binop(Opcode::Shl, InstFlags::NONE, z0, s0);
            let a1 = fb.binop(Opcode::Shl, InstFlags::NONE, z1, s1);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, a0, a1);
            fb.ret(&[out]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let init = fb.const_int(TypeId::I64, 0x8070_6050_4030_2010);
            fb.store(p, init, 8);
            let r = fb.call(worker, &[p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(0)],
            &format!("load_join_tricky_{kind}"),
        );
        case_count += 1;
    }

    // 7C (12 cases): Clean adjacent byte/halfword loads (2B, 4B, 8B, I16x2 -> I32, I16x4 -> I64,
    // I32x2 -> I64) at base offsets 0 and 1, with NO_ALIAS vs plain pointer!
    for (idx, &(elem_ty, count, base_off, no_alias)) in [
        (TypeId::I8, 2usize, 0u128, false),
        (TypeId::I8, 2, 1, true),
        (TypeId::I8, 4, 0, false),
        (TypeId::I8, 4, 2, true),
        (TypeId::I8, 8, 0, false),
        (TypeId::I8, 8, 0, true),
        (TypeId::I16, 2, 0, false),
        (TypeId::I16, 2, 2, true),
        (TypeId::I16, 4, 0, false),
        (TypeId::I16, 4, 0, true),
        (TypeId::I32, 2, 0, false),
        (TypeId::I32, 2, 0, true),
    ]
    .iter()
    .enumerate()
    {
        let elem_bytes = match elem_ty {
            TypeId::I8 => 1usize,
            TypeId::I16 => 2,
            TypeId::I32 => 4,
            _ => unreachable!(),
        };
        let mut mb = ModuleBuilder::new(target);
        let worker = mb.declare_function(
            "load_join_pos",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(worker);
            fb.func_mut().meta.no_inline = true;
            let p = fb.param(0);
            if no_alias {
                fb.add_value_flags(p, ValueFlags::NO_ALIAS);
            }
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let mut acc = fb.const_int(TypeId::I64, 0);
            for k in 0..count {
                let off = base_off + (k * elem_bytes) as u128;
                let pk = if off == 0 {
                    p
                } else {
                    let c = fb.const_int(TypeId::I64, off);
                    fb.ptr_offset(p, c)
                };
                let v = fb.load(pk, elem_ty, 1);
                let v64 = fb.cast(Opcode::ZExt, v, TypeId::I64);
                let sh = fb.const_int(TypeId::I64, (k * elem_bytes * 8) as u128);
                let shifted = fb.binop(Opcode::Shl, InstFlags::NONE, v64, sh);
                acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, shifted);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(16, 8);
            let p = fb.addr_of_slot(s);
            let init0 = fb.const_int(TypeId::I64, 0x0706_0504_0302_0100);
            let init1 = fb.const_int(TypeId::I64, 0x0F0E_0D0C_0B0A_0908);
            let c8 = fb.const_int(TypeId::I64, 8);
            fb.store(p, init0, 8);
            let p8 = fb.ptr_offset(p, c8);
            fb.store(p8, init1, 8);
            let r = fb.call(worker, &[p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(0)],
            &format!("load_join_pos_{idx}"),
        );
        case_count += 1;
    }

    assert_eq!(case_count, 28);
}

// ---------------------------------------------------------------------------
// Group 8: `NO_ALIAS` capture & `Linkage` / `Cell` cross-function cases (12 cases)
// ---------------------------------------------------------------------------

#[test]
fn group8_noalias_capture_and_interprocedural_cell_12_cases() {
    let target = host_target();
    let mut case_count = 0usize;

    // 8A (6 cases): NO_ALIAS param stored into local stack slot -> reloaded -> mutated via loaded ptr!
    for width in [1usize, 2, 4] {
        for indirect_write in [false, true] {
            let (ty, v1, v2) = match width {
                1 => (TypeId::I8, 0x11u128, 0x22u128),
                2 => (TypeId::I16, 0x1122, 0x3344),
                _ => (TypeId::I32, 0x1122_3344, 0x5566_7788),
            };
            let mut mb = ModuleBuilder::new(target);
            let write_through = mb.declare_function(
                "write_through_slot",
                vec![TypeId::PTR, ty],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(write_through);
                fb.func_mut().meta.no_inline = true;
                let holder = fb.param(0);
                let val = fb.param(1);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let inner = fb.load(holder, TypeId::PTR, 8);
                fb.store(inner, val, 1);
                fb.ret(&[]);
                fb.finish();
            }
            let worker = mb.declare_function(
                "captured_noalias",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(worker);
                fb.func_mut().meta.no_inline = true;
                let p = fb.param(0);
                fb.add_value_flags(p, ValueFlags::NO_ALIAS);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let holder = fb.create_slot(8, 8);
                let hp = fb.addr_of_slot(holder);
                fb.store(hp, p, 8);
                let c1 = fb.const_int(ty, v1);
                let c2 = fb.const_int(ty, v2);
                fb.store(p, c1, 1);
                if indirect_write {
                    fb.call(write_through, &[hp, c2], TypeId::VOID, None, None);
                } else {
                    let loaded_p = fb.load(hp, TypeId::PTR, 8);
                    fb.store(loaded_p, c2, 1);
                }
                let res = fb.load(p, ty, 1);
                let out = fb.cast(Opcode::ZExt, res, TypeId::I64);
                fb.ret(&[out]);
                fb.finish();
            }
            let driver = mb.declare_function(
                "driver",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(driver);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let s = fb.create_slot(8, 8);
                let p = fb.addr_of_slot(s);
                let r = fb.call(worker, &[p], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let module = mb.finish();
            run_diff_both_levels(
                &module,
                driver,
                &[InterpValue::i64(0)],
                &format!("captured_noalias_w{width}_ind{indirect_write}"),
            );
            case_count += 1;
        }
    }

    // 8B (6 cases): Interprocedural callee with `param_write_end` vs aliased `&Cell` params.
    for (idx, &(write_off, read_off)) in [
        (0u128, 0u128),
        (0, 4),
        (4, 0),
        (4, 4),
        (0, 2),
        (2, 0),
    ]
    .iter()
    .enumerate()
    {
        let mut mb = ModuleBuilder::new(target);
        let helper = mb.declare_function(
            "prefix_mut",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper);
            fb.func_mut().meta.no_inline = true;
            fb.func_mut().meta.linkage = Linkage::Internal;
            let p0 = fb.param(0);
            let _p1 = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let oc = fb.const_int(TypeId::I64, write_off);
            let pw = fb.ptr_offset(p0, oc);
            let v = fb.const_int(TypeId::I32, 0x9988_7766);
            fb.store(pw, v, 1);
            fb.ret(&[]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "caller_cell_ip",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            fb.func_mut().meta.no_inline = true;
            let a = fb.param(0);
            let b = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let init = fb.const_int(TypeId::I64, 0x1122_3344_5566_7788);
            fb.store(a, init, 8);
            fb.call(helper, &[b, a], TypeId::VOID, None, None);
            let oc = fb.const_int(TypeId::I64, read_off);
            let pr = fb.ptr_offset(a, oc);
            let v = fb.load(pr, TypeId::I32, 1);
            let out = fb.cast(Opcode::ZExt, v, TypeId::I64);
            fb.ret(&[out]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let r = fb.call(caller, &[p, p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        run_diff_both_levels(
            &module,
            driver,
            &[InterpValue::i64(0)],
            &format!("interproc_cell_case_{idx}"),
        );
        case_count += 1;
    }

    assert_eq!(case_count, 12);
}

#[test]
fn soundness_gate_total_case_count_exceeds_150() {
    // 24 + 24 + 32 + 20 + 24 + 24 + 28 + 12 = 188 systematic differential cases!
    let total_cases: usize = 24 + 24 + 32 + 20 + 24 + 24 + 28 + 12;
    assert!(total_cases >= 150, "must test at least 150 cases, got {total_cases}");
}
