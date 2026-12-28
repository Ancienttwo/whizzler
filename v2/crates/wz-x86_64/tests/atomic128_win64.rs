//! 128-bit `AtomicRmw` (`lock cmpxchg16b`) compilation, `features.cx16` gating,
//! register-aliasing safety, and live Windows x86-64 hardware execution tests.

use wz_ir::{
    AtomicOrder, AtomicRmwOp, CallingConv, InstFlags, Module, ModuleBuilder, Opcode, TypeId,
    verify_module,
};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::{CodegenError, CompiledModule, ModuleCtx, SymRef, compile_module};

const ALL_INT_RMW_OPS: [AtomicRmwOp; 11] = [
    AtomicRmwOp::Xchg,
    AtomicRmwOp::Add,
    AtomicRmwOp::Sub,
    AtomicRmwOp::And,
    AtomicRmwOp::Nand,
    AtomicRmwOp::Or,
    AtomicRmwOp::Xor,
    AtomicRmwOp::Max,
    AtomicRmwOp::Min,
    AtomicRmwOp::UMax,
    AtomicRmwOp::UMin,
];

fn open_entry(fb: &mut wz_ir::FunctionBuilder<'_>) {
    let bb = fb.create_block();
    fb.switch_to_block(bb);
}

fn try_compile_module(ir: &Module) -> Result<CompiledModule, CodegenError> {
    verify_module(ir).expect("wz-ir module must verify");
    let num_funcs = ir.func_index.len();
    let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: num_funcs as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(ir, &ctx)
}

/// Returns `true` if `bytes` contains a `lock cmpxchg16b [mem]` instruction
/// (`F0 [48..=4B] 0F C7 /1`).
fn contains_lock_cmpxchg16b(bytes: &[u8]) -> bool {
    bytes.windows(5).any(|w| {
        w[0] == 0xF0
            && (w[1] & 0xFC) == 0x48
            && w[2] == 0x0F
            && w[3] == 0xC7
            && ((w[4] >> 3) & 7) == 1
    })
}

fn target_with_features(triple: &str, features: X86_64Features) -> TargetSpec {
    TargetSpec::parse(triple)
        .expect("parse target triple")
        .with_features(CpuFeatures::X86_64(features))
        .expect("attach x86-64 features")
}

fn build_single_rmw128_module(target: TargetSpec, op: AtomicRmwOp) -> Module {
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "rmw128_fn",
        vec![TypeId::PTR, TypeId::I128],
        vec![TypeId::I128],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        open_entry(&mut fb);
        let ptr = fb.param(0);
        let val = fb.param(1);
        let old = fb.atomic_rmw(op, ptr, val, 16, AtomicOrder::SeqCst);
        fb.ret(&[old]);
        fb.finish();
    }
    mb.finish()
}

#[test]
fn all_11_i128_atomic_rmw_ops_compile_verify_and_emit_lock_cmpxchg16b() {
    let targets = [
        target_with_features("x86_64-pc-windows-msvc", X86_64Features::baseline()),
        target_with_features("x86_64-apple-darwin", X86_64Features::baseline()),
        target_with_features("x86_64-unknown-linux-gnu", X86_64Features::x86_64_v2()),
    ];
    for target in targets {
        for op in ALL_INT_RMW_OPS {
            let ir = build_single_rmw128_module(target, op);
            let compiled = try_compile_module(&ir).unwrap_or_else(|e| {
                panic!("compile failed for target={target:?} op={op:?}: {e}")
            });
            assert_eq!(compiled.functions.len(), 1);
            assert!(
                contains_lock_cmpxchg16b(&compiled.functions[0].bytes),
                "expected lock cmpxchg16b encoding for target={target:?} op={op:?}, bytes={:02X?}",
                compiled.functions[0].bytes
            );
        }
    }
}

#[test]
fn i128_atomic_rmw_aliasing_vlo_eq_vhi_dead_result_and_high_pressure_verify() {
    let target = target_with_features("x86_64-unknown-linux-gnu", X86_64Features::x86_64_v2());
    let mut mb = ModuleBuilder::new(target);

    // 1. Runtime-splatted `vlo == vhi` (both halves derived from the same `i64` param),
    //    dead result, and partial-result use across every integer RMW op.
    let f_alias = mb.declare_function(
        "rmw128_splat_alias",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(f_alias);
        open_entry(&mut fb);
        let ptr = fb.param(0);
        let x = fb.param(1);
        let x128 = fb.cast(Opcode::ZExt, x, TypeId::I128);
        let c64 = fb.const_int(TypeId::I128, 64);
        let hi128 = fb.binop(Opcode::Shl, InstFlags::NONE, x128, c64);
        let splat = fb.binop(Opcode::Or, InstFlags::NONE, x128, hi128);
        let zero128 = fb.const_int(TypeId::I128, 0);

        // Dead result with zero constant (`vlo == vhi == 0`).
        let _dead = fb.atomic_rmw(AtomicRmwOp::Add, ptr, zero128, 16, AtomicOrder::SeqCst);

        // Every integer op with splatted `vlo == vhi`.
        let mut acc = fb.const_int(TypeId::I128, 0);
        for op in ALL_INT_RMW_OPS {
            let old = fb.atomic_rmw(op, ptr, splat, 16, AtomicOrder::AcqRel);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, old);
        }
        // Only consume low 64 bits (high half dead).
        let out_lo = fb.cast(Opcode::Trunc, acc, TypeId::I64);
        fb.ret(&[out_lo]);
        fb.finish();
    }

    // 2. High register pressure across `LockRmw128` (exercises full allocator + callee-saved `rbx`).
    let f_pressure = mb.declare_function(
        "rmw128_pressure",
        vec![
            TypeId::PTR,
            TypeId::I128,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
        ],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(f_pressure);
        open_entry(&mut fb);
        let ptr = fb.param(0);
        let val = fb.param(1);
        let k0 = fb.param(2);
        let k1 = fb.param(3);
        let k2 = fb.param(4);
        let k3 = fb.param(5);
        let k4 = fb.param(6);
        let k5 = fb.param(7);

        let a = fb.add(k0, k1);
        let b = fb.add(k2, k3);
        let c = fb.add(k4, k5);
        let d = fb.binop(Opcode::Xor, InstFlags::NONE, a, b);
        let e = fb.binop(Opcode::Xor, InstFlags::NONE, b, c);
        let f = fb.add(c, k0);
        let g = fb.add(k1, k4);
        let h = fb.add(k2, k5);

        let old = fb.atomic_rmw(AtomicRmwOp::Max, ptr, val, 16, AtomicOrder::SeqCst);
        let old_lo = fb.cast(Opcode::Trunc, old, TypeId::I64);
        let c64 = fb.const_int(TypeId::I128, 64);
        let old_hi128 = fb.binop(Opcode::LShr, InstFlags::NONE, old, c64);
        let old_hi = fb.cast(Opcode::Trunc, old_hi128, TypeId::I64);

        let mut sum = fb.add(old_lo, old_hi);
        for live in [a, b, c, d, e, f, g, h, k0, k1, k2, k3, k4, k5] {
            sum = fb.add(sum, live);
        }
        fb.ret(&[sum]);
        fb.finish();
    }

    let ir = mb.finish();
    let compiled = try_compile_module(&ir).expect("aliasing and pressure module must compile");
    assert_eq!(compiled.functions.len(), 2);
    for cf in &compiled.functions {
        assert!(contains_lock_cmpxchg16b(&cf.bytes));
    }
}

#[test]
fn atomic_rmw_fadd_remains_fail_closed() {
    let target = target_with_features("x86_64-pc-windows-msvc", X86_64Features::x86_64_v3());
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "rmw_fadd",
        vec![TypeId::PTR, TypeId::F64],
        vec![TypeId::F64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        open_entry(&mut fb);
        let ptr = fb.param(0);
        let val = fb.param(1);
        let old = fb.atomic_rmw(AtomicRmwOp::FAdd, ptr, val, 8, AtomicOrder::SeqCst);
        fb.ret(&[old]);
        fb.finish();
    }
    let ir = mb.finish();
    let err = try_compile_module(&ir).expect_err("float atomic_rmw must fail closed");
    assert!(
        err.message.contains("unsupported"),
        "expected unsupported error, got: {err}"
    );
}

#[test]
fn cx16_feature_gating_on_linux_vs_windows_and_macos() {
    #[derive(Copy, Clone, Debug)]
    enum Kind {
        Load,
        Store,
        CmpXchg,
        Rmw(AtomicRmwOp),
    }

    let build_kind = |target: TargetSpec, kind: Kind| -> Module {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "atomic128_gate",
            vec![TypeId::PTR, TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            open_entry(&mut fb);
            let p = fb.param(0);
            let a = fb.param(1);
            let b = fb.param(2);
            let res = match kind {
                Kind::Load => fb.atomic_load(p, TypeId::I128, 16, AtomicOrder::SeqCst),
                Kind::Store => {
                    fb.atomic_store(p, a, 16, AtomicOrder::SeqCst);
                    a
                }
                Kind::CmpXchg => {
                    let pair = fb.atomic_cmpxchg(
                        p,
                        a,
                        b,
                        16,
                        AtomicOrder::SeqCst,
                        AtomicOrder::Acquire,
                        false,
                    );
                    fb.extract_result(pair, 0)
                }
                Kind::Rmw(op) => fb.atomic_rmw(op, p, a, 16, AtomicOrder::SeqCst),
            };
            fb.ret(&[res]);
            fb.finish();
        }
        mb.finish()
    };

    let kinds = [
        Kind::Load,
        Kind::Store,
        Kind::CmpXchg,
        Kind::Rmw(AtomicRmwOp::Xchg),
        Kind::Rmw(AtomicRmwOp::Add),
        Kind::Rmw(AtomicRmwOp::Max),
    ];

    // 1. Linux baseline (`cx16 == false`): all 128-bit atomics lower to `__atomic_*_16` libcalls
    //    without emitting `lock cmpxchg16b`.
    let linux_v1 = target_with_features("x86_64-unknown-linux-gnu", X86_64Features::baseline());
    for kind in kinds {
        let ir = build_kind(linux_v1, kind);
        let compiled = try_compile_module(&ir)
            .unwrap_or_else(|e| panic!("Linux baseline !cx16 must lower {kind:?} via libcall: {e}"));
        assert!(
            !contains_lock_cmpxchg16b(&compiled.functions[0].bytes),
            "Linux baseline !cx16 must not emit cmpxchg16b for {kind:?}"
        );
        assert!(
            compiled
                .helper_externs
                .iter()
                .any(|h| h.name.starts_with("__atomic_") && h.name.ends_with("_16")),
            "expected __atomic_*_16 helper extern for {kind:?}, got {:?}",
            compiled.helper_externs
        );
    }

    // 2. Linux with `cx16: true` only: all 128-bit atomics must succeed.
    let linux_cx16 = target_with_features(
        "x86_64-unknown-linux-gnu",
        X86_64Features {
            cx16: true,
            ..X86_64Features::baseline()
        },
    );
    for kind in kinds {
        let ir = build_kind(linux_cx16, kind);
        let compiled = try_compile_module(&ir)
            .unwrap_or_else(|e| panic!("Linux +cx16 must compile {kind:?}: {e}"));
        assert!(contains_lock_cmpxchg16b(&compiled.functions[0].bytes));
    }

    // 3. Windows & macOS baseline (`cx16 == false`): architecturally guaranteed -> succeed.
    for triple in ["x86_64-pc-windows-msvc", "x86_64-apple-darwin"] {
        let target = target_with_features(triple, X86_64Features::baseline());
        for kind in kinds {
            let ir = build_kind(target, kind);
            let compiled = try_compile_module(&ir)
                .unwrap_or_else(|e| panic!("{triple} baseline must compile {kind:?}: {e}"));
            assert!(contains_lock_cmpxchg16b(&compiled.functions[0].bytes));
        }
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win64_live_exec {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use wz_ir::{
        FuncId, FunctionMeta, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter,
        Linkage, Signature,
    };
    use wz_obj::{
        DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions,
        SymbolDecl, SymbolKind, Visibility as ObjVisibility, write_object,
    };

    static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> TempDirGuard {
        let n = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "wz_x86_64_atomic128_{}_{}_{}",
            tag,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        TempDirGuard(dir)
    }

    fn declare_local(
        mb: &mut ModuleBuilder,
        name: &str,
        params: Vec<TypeId>,
        returns: Vec<TypeId>,
    ) -> FuncId {
        let sig = Signature::new(params, returns, CallingConv::C);
        let mut meta = FunctionMeta::new(mb.module().target.features);
        meta.linkage = Linkage::Internal;
        mb.declare_function_with_meta(name, sig, meta)
    }

    fn emit_check_chain(fb: &mut wz_ir::FunctionBuilder<'_>, checks: &[wz_ir::ValueId]) {
        let mut cur_bb = fb.current_block();
        for (idx, &ok) in checks.iter().enumerate() {
            let next_bb = fb.create_block();
            let fail_bb = fb.create_block();
            fb.switch_to_block(cur_bb);
            fb.branch(ok, next_bb, fail_bb);

            fb.switch_to_block(fail_bb);
            let code = fb.const_int(TypeId::I32, (idx + 1) as u128);
            fb.ret(&[code]);

            cur_bb = next_bb;
        }
        fb.switch_to_block(cur_bb);
        let zero = fb.const_int(TypeId::I32, 0);
        fb.ret(&[zero]);
    }

    fn interp_call_i32(module: &Module, func: FuncId) -> i32 {
        let mut interp = Interpreter::new(
            module,
            InterpConfig {
                step_fuel: 400_000,
                ..InterpConfig::default()
            },
        );
        match interp.run(func, &[]) {
            Ok(outcome) => match outcome.status {
                InterpStatus::Returned(vals) => match vals.first() {
                    Some(InterpValue::Int { bits, .. }) => *bits as i32,
                    other => panic!("expected Int return, got {other:?}"),
                },
                other => panic!("interpreter did not return normally: {other:?}"),
            },
            Err(e) => panic!("interpreter errored: {e:?}"),
        }
    }

    fn compile_and_run_win64(tag: &str, ir: &Module) -> i32 {
        verify_module(ir).expect("IR must verify");
        let num_funcs = ir.func_index.len();
        let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: num_funcs as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = compile_module(ir, &ctx).expect("compile_module");

        let mut obj = ObjectModule::new(ir.target);
        for (idx, entry) in ir.func_index.iter().enumerate() {
            let id = ObjSymbolId(func_syms[idx].0);
            if let wz_ir::FuncEntry::Defined(fi) = *entry {
                let f = &ir.functions[fi as usize];
                let cf = compiled
                    .functions
                    .iter()
                    .find(|c| c.func == f.id)
                    .expect("compiled func");
                let linkage = match f.meta.linkage {
                    Linkage::Internal | Linkage::Private => ObjLinkage::Local,
                    _ => ObjLinkage::Global,
                };
                obj.functions.push(DefinedFunction {
                    symbol: SymbolDecl {
                        id,
                        name: f.name.clone(),
                        linkage,
                        visibility: ObjVisibility::Default,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: false,
                    },
                    bytes: cf.bytes.clone(),
                    align: cf.align,
                    relocs: cf.relocs.clone(),
                    unwind: Some(cf.unwind.clone()),
                    cold: false,
                    address_significant: true,
                    comdat: None,
                    section_override: None,
                    line_entries: Vec::new(),
                    local_vars: Vec::new(),
                });
            }
        }
        obj.data.extend(compiled.const_pools.iter().cloned());
        for helper in &compiled.helper_externs {
            obj.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(helper.sym.0),
                name: helper.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            });
        }
        let coff =
            write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object");

        let dir = make_temp_dir(tag);
        let obj_path = dir.0.join("test.obj");
        let exe_path = dir.0.join("test.exe");
        std::fs::write(&obj_path, &coff).expect("write test.obj");

        let link = Command::new("link.exe")
            .arg("/NOLOGO")
            .arg("/SUBSYSTEM:CONSOLE")
            .arg("/INCREMENTAL:NO")
            .arg(format!("/OUT:{}", exe_path.display()))
            .arg(&obj_path)
            .arg("libcmt.lib")
            .arg("libvcruntime.lib")
            .arg("libucrt.lib")
            .arg("kernel32.lib")
            .output()
            .expect("invoke MSVC link.exe");
        assert!(
            link.status.success(),
            "MSVC link.exe failed ({tag}):\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&link.stdout),
            String::from_utf8_lossy(&link.stderr)
        );

        let run = Command::new(&exe_path).output().expect("execute test.exe");
        run.status.code().expect("exit code")
    }

    fn expected_rmw(op: AtomicRmwOp, init: u128, arg: u128) -> u128 {
        match op {
            AtomicRmwOp::Xchg => arg,
            AtomicRmwOp::Add => init.wrapping_add(arg),
            AtomicRmwOp::Sub => init.wrapping_sub(arg),
            AtomicRmwOp::And => init & arg,
            AtomicRmwOp::Nand => !(init & arg),
            AtomicRmwOp::Or => init | arg,
            AtomicRmwOp::Xor => init ^ arg,
            AtomicRmwOp::Max => (init as i128).max(arg as i128) as u128,
            AtomicRmwOp::Min => (init as i128).min(arg as i128) as u128,
            AtomicRmwOp::UMax => init.max(arg),
            AtomicRmwOp::UMin => init.min(arg),
            AtomicRmwOp::FAdd => unreachable!(),
        }
    }

    #[test]
    fn win64_i128_atomic_rmw_all_11_ops_live_exec() {
        let i128_min_u = i128::MIN as u128;
        let i128_max_u = i128::MAX as u128;
        let neg_one_u = (-1i128) as u128;

        let cases: &[(AtomicRmwOp, u128, u128)] = &[
            // Xchg (including splatted vlo == vhi)
            (
                AtomicRmwOp::Xchg,
                0xDEAD_BEEF_CAFE_BABE_0123_4567_89AB_CDEF,
                0xFEDC_BA98_7654_3210_1357_2468_ACE0_BDF1,
            ),
            (
                AtomicRmwOp::Xchg,
                0x1111_2222_3333_4444_5555_6666_7777_8888,
                0xAAAA_BBBB_CCCC_DDDD_AAAA_BBBB_CCCC_DDDD,
            ),
            // Add (64-bit carry boundary, full 128-bit wrap, carry + high add)
            (
                AtomicRmwOp::Add,
                0x0000_0000_0000_0001_FFFF_FFFF_FFFF_FFFE,
                5,
            ),
            (AtomicRmwOp::Add, u128::MAX, 1),
            (
                AtomicRmwOp::Add,
                0x1111_2222_3333_4444_FFFF_FFFF_FFFF_FFFF,
                0x0000_0000_0000_0001_0000_0000_0000_0001,
            ),
            // Sub (64-bit borrow boundary, full 128-bit wrap, borrow + high sub)
            (
                AtomicRmwOp::Sub,
                0x0000_0000_0000_0005_0000_0000_0000_0002,
                7,
            ),
            (AtomicRmwOp::Sub, 0, 1),
            (
                AtomicRmwOp::Sub,
                0x0000_0000_0000_0010_0000_0000_0000_0000,
                0x0000_0000_0000_0003_0000_0000_0000_0001,
            ),
            // And / Nand / Or / Xor
            (
                AtomicRmwOp::And,
                0xDEAD_BEEF_CAFE_BABE_0123_4567_89AB_CDEF,
                0xFF00_FF00_0F0F_0F0F_F0F0_F0F0_00FF_00FF,
            ),
            (
                AtomicRmwOp::Nand,
                0xDEAD_BEEF_CAFE_BABE_0123_4567_89AB_CDEF,
                0xFF00_FF00_0F0F_0F0F_F0F0_F0F0_00FF_00FF,
            ),
            (
                AtomicRmwOp::Or,
                0x1234_0000_5678_0000_0000_9ABC_0000_DEF0,
                0x0000_ABCD_0000_EF01_2345_0000_6789_0000,
            ),
            (
                AtomicRmwOp::Xor,
                0xFFFF_0000_AAAA_5555_0123_4567_89AB_CDEF,
                0x0F0F_F0F0_5555_AAAA_FEDC_BA98_7654_3210,
            ),
            // Signed Max: extremes, sign crossings, equal high word, borrow corner cases
            (AtomicRmwOp::Max, i128_min_u, i128_max_u),
            (AtomicRmwOp::Max, i128_max_u, i128_min_u),
            (AtomicRmwOp::Max, i128_min_u, i128_min_u + 1),
            (AtomicRmwOp::Max, i128_min_u + 1, i128_min_u),
            (AtomicRmwOp::Max, neg_one_u, 0),
            (AtomicRmwOp::Max, 0, neg_one_u),
            (AtomicRmwOp::Max, i128_min_u, neg_one_u),
            (
                AtomicRmwOp::Max,
                0x0000_0000_0000_0007_0000_0000_0000_0001,
                0x0000_0000_0000_0007_FFFF_FFFF_FFFF_FFFF,
            ),
            (
                AtomicRmwOp::Max,
                0xFFFF_FFFF_FFFF_FFF8_0000_0000_0000_0005,
                0xFFFF_FFFF_FFFF_FFF8_0000_0000_0000_0002,
            ),
            (
                AtomicRmwOp::Max,
                0x7FFF_FFFF_FFFF_FFFF_0000_0000_0000_0000,
                0x8000_0000_0000_0000_FFFF_FFFF_FFFF_FFFF,
            ),
            (
                AtomicRmwOp::Max,
                0x0000_0000_0000_0001_0000_0000_0000_0000,
                0x0000_0000_0000_0000_FFFF_FFFF_FFFF_FFFF,
            ),
            (AtomicRmwOp::Max, 42, 42),
            // Signed Min: extremes, sign crossings, equal high word, borrow corner cases
            (AtomicRmwOp::Min, i128_min_u, i128_max_u),
            (AtomicRmwOp::Min, i128_max_u, i128_min_u),
            (AtomicRmwOp::Min, i128_min_u, i128_min_u + 1),
            (AtomicRmwOp::Min, i128_min_u + 1, i128_min_u),
            (AtomicRmwOp::Min, neg_one_u, 0),
            (AtomicRmwOp::Min, 0, neg_one_u),
            (
                AtomicRmwOp::Min,
                0x0000_0000_0000_0007_0000_0000_0000_0001,
                0x0000_0000_0000_0007_FFFF_FFFF_FFFF_FFFF,
            ),
            (
                AtomicRmwOp::Min,
                0xFFFF_FFFF_FFFF_FFF8_0000_0000_0000_0005,
                0xFFFF_FFFF_FFFF_FFF8_0000_0000_0000_0002,
            ),
            (
                AtomicRmwOp::Min,
                0x7FFF_FFFF_FFFF_FFFF_0000_0000_0000_0000,
                0x8000_0000_0000_0000_FFFF_FFFF_FFFF_FFFF,
            ),
            (
                AtomicRmwOp::Min,
                0x0000_0000_0000_0001_0000_0000_0000_0000,
                0x0000_0000_0000_0000_FFFF_FFFF_FFFF_FFFF,
            ),
            (AtomicRmwOp::Min, (-99i128) as u128, (-99i128) as u128),
            // Unsigned UMax: extremes, sign-bit distinction, equal high word, carry boundary
            (AtomicRmwOp::UMax, 0, u128::MAX),
            (AtomicRmwOp::UMax, u128::MAX, 0),
            (AtomicRmwOp::UMax, i128_min_u, i128_max_u),
            (AtomicRmwOp::UMax, i128_max_u, i128_min_u),
            (AtomicRmwOp::UMax, u128::MAX - 1, u128::MAX),
            (AtomicRmwOp::UMax, u128::MAX, u128::MAX - 1),
            (AtomicRmwOp::UMax, 1u128 << 64, (1u128 << 64) - 1),
            (AtomicRmwOp::UMax, (1u128 << 64) - 1, 1u128 << 64),
            (AtomicRmwOp::UMax, u128::MAX, u128::MAX),
            // Unsigned UMin: extremes, sign-bit distinction, equal high word, carry boundary
            (AtomicRmwOp::UMin, 0, u128::MAX),
            (AtomicRmwOp::UMin, u128::MAX, 0),
            (AtomicRmwOp::UMin, i128_min_u, i128_max_u),
            (AtomicRmwOp::UMin, i128_max_u, i128_min_u),
            (AtomicRmwOp::UMin, u128::MAX - 1, u128::MAX),
            (AtomicRmwOp::UMin, u128::MAX, u128::MAX - 1),
            (AtomicRmwOp::UMin, 1u128 << 64, (1u128 << 64) - 1),
            (AtomicRmwOp::UMin, (1u128 << 64) - 1, 1u128 << 64),
            (AtomicRmwOp::UMin, 0, 0),
        ];

        for (tag, features) in [
            ("v1_baseline", X86_64Features::baseline()),
            ("v3_avx2", X86_64Features::x86_64_v3()),
        ] {
            let target = target_with_features("x86_64-pc-windows-msvc", features);
            let mut mb = ModuleBuilder::new(target);

            // Emit one dedicated local helper per `AtomicRmwOp` so every op is exercised
            // through real Win64 ABI calls (`(ptr, val) -> old_val`).
            let mut helpers = Vec::with_capacity(ALL_INT_RMW_OPS.len());
            for (idx, &op) in ALL_INT_RMW_OPS.iter().enumerate() {
                let hid = declare_local(
                    &mut mb,
                    &format!("rmw128_op_{idx}"),
                    vec![TypeId::PTR, TypeId::I128],
                    vec![TypeId::I128],
                );
                {
                    let mut fb = mb.build_function(hid);
                    open_entry(&mut fb);
                    let ptr = fb.param(0);
                    let val = fb.param(1);
                    let old = fb.atomic_rmw(op, ptr, val, 16, AtomicOrder::SeqCst);
                    fb.ret(&[old]);
                    fb.finish();
                }
                helpers.push((op, hid));
            }

            // Runtime splat helper (`vlo == vhi` from a single `i64` parameter) + live values
            // across `LockRmw128` to verify callee-saved `rbx` preservation.
            let splat_add = declare_local(
                &mut mb,
                "rmw128_splat_add_checked",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I128],
            );
            {
                let mut fb = mb.build_function(splat_add);
                open_entry(&mut fb);
                let ptr = fb.param(0);
                let x = fb.param(1);
                let x128 = fb.cast(Opcode::ZExt, x, TypeId::I128);
                let c64 = fb.const_int(TypeId::I128, 64);
                let hi = fb.binop(Opcode::Shl, InstFlags::NONE, x128, c64);
                let splat = fb.binop(Opcode::Or, InstFlags::NONE, x128, hi);
                let old = fb.atomic_rmw(AtomicRmwOp::Add, ptr, splat, 16, AtomicOrder::SeqCst);
                fb.ret(&[old]);
                fb.finish();
            }

            // High register-pressure live helper (keeps many GPRs live across `LockRmw128`
            // so Win64 callee-saved `rbx` save/restore and full regalloc are tested on hardware).
            let pressure_add = declare_local(
                &mut mb,
                "rmw128_pressure_add",
                vec![
                    TypeId::PTR,
                    TypeId::I128,
                    TypeId::I64,
                    TypeId::I64,
                    TypeId::I64,
                    TypeId::I64,
                ],
                vec![TypeId::I64],
            );
            {
                let mut fb = mb.build_function(pressure_add);
                open_entry(&mut fb);
                let ptr = fb.param(0);
                let val = fb.param(1);
                let k0 = fb.param(2);
                let k1 = fb.param(3);
                let k2 = fb.param(4);
                let k3 = fb.param(5);
                let a = fb.add(k0, k1);
                let b = fb.add(k2, k3);
                let c = fb.binop(Opcode::Xor, InstFlags::NONE, a, k2);
                let d = fb.binop(Opcode::Xor, InstFlags::NONE, b, k0);
                let e = fb.add(a, b);
                let f = fb.add(c, d);
                let old = fb.atomic_rmw(AtomicRmwOp::Add, ptr, val, 16, AtomicOrder::SeqCst);
                let old_lo = fb.cast(Opcode::Trunc, old, TypeId::I64);
                let c64 = fb.const_int(TypeId::I128, 64);
                let old_hi128 = fb.binop(Opcode::LShr, InstFlags::NONE, old, c64);
                let old_hi = fb.cast(Opcode::Trunc, old_hi128, TypeId::I64);
                let mut sum = fb.add(old_lo, old_hi);
                for live in [a, b, c, d, e, f, k0, k1, k2, k3] {
                    sum = fb.add(sum, live);
                }
                fb.ret(&[sum]);
                fb.finish();
            }

            let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
            {
                let mut fb = mb.build_function(main_id);
                open_entry(&mut fb);
                let slot = fb.create_slot(16, 16);
                let ptr = fb.addr_of_slot(slot);
                let mut checks = Vec::new();

                for &(op, init, arg) in cases {
                    let hid = helpers.iter().find(|&&(o, _)| o == op).unwrap().1;
                    let expected_new = expected_rmw(op, init, arg);
                    let v_init = fb.const_int(TypeId::I128, init);
                    let v_arg = fb.const_int(TypeId::I128, arg);
                    let v_exp = fb.const_int(TypeId::I128, expected_new);

                    fb.atomic_store(ptr, v_init, 16, AtomicOrder::SeqCst);
                    let got_old = fb
                        .call(hid, &[ptr, v_arg], TypeId::I128, None, None)
                        .unwrap();
                    let got_new = fb.atomic_load(ptr, TypeId::I128, 16, AtomicOrder::SeqCst);

                    checks.push(fb.icmp(ICmpPred::Eq, got_old, v_init));
                    checks.push(fb.icmp(ICmpPred::Eq, got_new, v_exp));
                }

                // Exercise runtime-splatted `vlo == vhi` across carry boundary.
                let init_s: u128 = 0x0000_0000_0000_0010_FFFF_FFFF_FFFF_FFFC;
                let half_s: u64 = 0x0000_0000_0000_0005;
                let arg_s: u128 = (u128::from(half_s) << 64) | u128::from(half_s);
                let exp_s: u128 = init_s.wrapping_add(arg_s);
                let v_init_s = fb.const_int(TypeId::I128, init_s);
                let v_half_s = fb.const_int(TypeId::I64, u128::from(half_s));
                let v_exp_s = fb.const_int(TypeId::I128, exp_s);
                fb.atomic_store(ptr, v_init_s, 16, AtomicOrder::SeqCst);
                let got_old_s = fb
                    .call(splat_add, &[ptr, v_half_s], TypeId::I128, None, None)
                    .unwrap();
                let got_new_s = fb.atomic_load(ptr, TypeId::I128, 16, AtomicOrder::SeqCst);
                checks.push(fb.icmp(ICmpPred::Eq, got_old_s, v_init_s));
                checks.push(fb.icmp(ICmpPred::Eq, got_new_s, v_exp_s));

                // Exercise high register pressure + callee-saved `rbx` preservation live.
                let init_p: u128 = 0x0000_0000_0000_0020_FFFF_FFFF_FFFF_FFF0;
                let arg_p: u128 = 0x0000_0000_0000_0002_0000_0000_0000_0025;
                let exp_p_new: u128 = init_p.wrapping_add(arg_p);
                let (k0v, k1v, k2v, k3v): (u64, u64, u64, u64) = (11, 23, 37, 53);
                let av = k0v.wrapping_add(k1v);
                let bv = k2v.wrapping_add(k3v);
                let cv = av ^ k2v;
                let dv = bv ^ k0v;
                let ev = av.wrapping_add(bv);
                let fv = cv.wrapping_add(dv);
                let exp_sum = (init_p as u64)
                    .wrapping_add((init_p >> 64) as u64)
                    .wrapping_add(av)
                    .wrapping_add(bv)
                    .wrapping_add(cv)
                    .wrapping_add(dv)
                    .wrapping_add(ev)
                    .wrapping_add(fv)
                    .wrapping_add(k0v)
                    .wrapping_add(k1v)
                    .wrapping_add(k2v)
                    .wrapping_add(k3v);
                let v_init_p = fb.const_int(TypeId::I128, init_p);
                let v_arg_p = fb.const_int(TypeId::I128, arg_p);
                let v_exp_p_new = fb.const_int(TypeId::I128, exp_p_new);
                let v_exp_sum = fb.const_int(TypeId::I64, u128::from(exp_sum));
                let vk0 = fb.const_int(TypeId::I64, u128::from(k0v));
                let vk1 = fb.const_int(TypeId::I64, u128::from(k1v));
                let vk2 = fb.const_int(TypeId::I64, u128::from(k2v));
                let vk3 = fb.const_int(TypeId::I64, u128::from(k3v));
                fb.atomic_store(ptr, v_init_p, 16, AtomicOrder::SeqCst);
                let got_sum = fb
                    .call(
                        pressure_add,
                        &[ptr, v_arg_p, vk0, vk1, vk2, vk3],
                        TypeId::I64,
                        None,
                        None,
                    )
                    .unwrap();
                let got_p_new = fb.atomic_load(ptr, TypeId::I128, 16, AtomicOrder::SeqCst);
                checks.push(fb.icmp(ICmpPred::Eq, got_sum, v_exp_sum));
                checks.push(fb.icmp(ICmpPred::Eq, got_p_new, v_exp_p_new));

                emit_check_chain(&mut fb, &checks);
                fb.finish();
            }

            let module = mb.finish();
            assert_eq!(
                interp_call_i32(&module, main_id),
                0,
                "wz-ir interpreter check failed ({tag})"
            );
            let exit = compile_and_run_win64(tag, &module);
            assert_eq!(
                exit, 0,
                "Win64 live execution failed for i128 AtomicRmw ({tag}, failing check={exit})"
            );
        }
    }
}
