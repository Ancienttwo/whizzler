//! Comprehensive scalar IEEE-754 binary16 (`TypeId::F16`) codegen, ABI, and
//! native Windows x86-64 hardware execution tests for `wz-x86_64`.
//!
//! Covers both `X86_64Features::baseline()` (portable SSE2 soft conversion with zero
//! external libcalls) and `X86_64Features::x86_64_v3()` (hardware F16C `vcvtph2ps`/
//! `vcvtps2ph`) across Win64 PE/COFF and Linux SysV64 ELF64, plus native Win64
//! hardware execution including exhaustive 65,536-value `f16 <-> f32`/`f64` round-trips,
//! double-rounding killer inputs, every scalar `f16` opcode, and register + stack ABI.

use object::Object;
use wz_ir::{
    CallingConv, FCmpPred, FuncId, FunctionMeta, InstFlags, Linkage, Module, ModuleBuilder,
    Opcode, Signature, TypeId, ValueId, verify_module,
};
use wz_obj::{
    DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions, SymbolDecl,
    SymbolKind, Visibility as ObjVisibility, write_object,
};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

fn compile_and_write_object(ir: &Module) -> (CompiledModule, Vec<u8>) {
    if let Err(errs) = verify_module(ir) {
        panic!(
            "wz-ir verification failed: {errs:#?}\n{}",
            wz_ir::print_module(ir)
        );
    }

    let num_funcs = ir.func_index.len();
    let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(|i| SymRef(i + 1)).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: (num_funcs as u32) + 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(ir, &ctx).unwrap_or_else(|e| {
        panic!(
            "wz-x86_64 compile_module failed: {e}\n{}",
            wz_ir::print_module(ir)
        )
    });

    // Scalar f16 conversions must NEVER depend on external libgcc/compiler-rt symbols.
    for h in &compiled.helper_externs {
        assert!(
            !matches!(
                h.name.as_str(),
                "__gnu_h2f_ieee"
                    | "__gnu_f2h_ieee"
                    | "__extendhfsf2"
                    | "__extendhfdf2"
                    | "__truncsfhf2"
                    | "__truncdfhf2"
            ),
            "unexpected external f16 conversion libcall helper `{}`",
            h.name
        );
    }

    let mut obj = ObjectModule::new(ir.target);
    for (idx, entry) in ir.func_index.iter().enumerate() {
        let id = ObjSymbolId(func_syms[idx].0);
        match *entry {
            wz_ir::FuncEntry::Extern(ei) => {
                let ext = &ir.extern_funcs[ei as usize];
                obj.extern_symbols.push(SymbolDecl {
                    id,
                    name: ext.name.clone(),
                    linkage: ObjLinkage::External,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                });
            }
            wz_ir::FuncEntry::Defined(fi) => {
                let f = &ir.functions[fi as usize];
                let cf = compiled
                    .functions
                    .iter()
                    .find(|c| c.func == f.id)
                    .expect("compiled function");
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
    }
    obj.data.extend(compiled.const_pools.iter().cloned());
    for h in &compiled.helper_externs {
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(h.sym.0),
            name: h.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: if h.name == "_tls_index" {
                SymbolKind::Data
            } else {
                SymbolKind::Function
            },
            weak_import: false,
            verbatim_name: false,
        });
    }

    let bytes = write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object");
    let parsed = object::File::parse(&*bytes).expect("valid COFF/ELF object");
    assert!(
        parsed.sections().count() > 0,
        "emitted object must contain sections"
    );
    (compiled, bytes)
}

fn target_with_features(triple: &str, feats: X86_64Features) -> TargetSpec {
    let mut t = TargetSpec::parse(triple).unwrap();
    t.features = CpuFeatures::X86_64(feats);
    t
}

fn declare_fn(
    mb: &mut ModuleBuilder,
    name: &str,
    params: Vec<TypeId>,
    returns: Vec<TypeId>,
    cc: CallingConv,
    feats: X86_64Features,
    linkage: Linkage,
) -> FuncId {
    let sig = Signature::new(params, returns, cc);
    let mut meta = FunctionMeta::new(CpuFeatures::X86_64(feats));
    meta.linkage = linkage;
    mb.declare_function_with_meta(name, sig, meta)
}

/// Cross-platform compile + regalloc-verify + COFF/ELF parse test covering EVERY scalar `f16`
/// operation on both Win64 and Linux SysV64 under both baseline SSE2 and `x86-64-v3` (`f16c`).
#[test]
fn scalar_f16_all_ops_compile_win64_and_linux_baseline_and_v3() {
    let configs = [
        (
            "x86_64-pc-windows-msvc",
            CallingConv::Win64,
            X86_64Features::baseline(),
            false,
        ),
        (
            "x86_64-pc-windows-msvc",
            CallingConv::Win64,
            X86_64Features::x86_64_v3(),
            true,
        ),
        (
            "x86_64-unknown-linux-gnu",
            CallingConv::SysV64,
            X86_64Features::baseline(),
            false,
        ),
        (
            "x86_64-unknown-linux-gnu",
            CallingConv::SysV64,
            X86_64Features::x86_64_v3(),
            true,
        ),
    ];

    for (triple, cc, feats, expect_f16c) in configs {
        let target = target_with_features(triple, feats);
        let mut mb = ModuleBuilder::new(target);

        // 1. f32 -> f16 -> f32 roundtrip (checks hardware F16C emission vs baseline SSE2).
        let f_rt32 = declare_fn(
            &mut mb,
            "f16_roundtrip_f32",
            vec![TypeId::F32],
            vec![TypeId::F32],
            cc,
            feats,
            Linkage::External,
        );
        {
            let mut fb = mb.build_function(f_rt32);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let h = fb.cast(Opcode::FPTrunc, x, TypeId::F16);
            let y = fb.cast(Opcode::FPExt, h, TypeId::F32);
            fb.ret(&[y]);
            fb.finish();
        }

        // 2. f64 -> f16 -> f64 roundtrip.
        let f_rt64 = declare_fn(
            &mut mb,
            "f16_roundtrip_f64",
            vec![TypeId::F64],
            vec![TypeId::F64],
            cc,
            feats,
            Linkage::External,
        );
        {
            let mut fb = mb.build_function(f_rt64);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let h = fb.cast(Opcode::FPTrunc, x, TypeId::F16);
            let y = fb.cast(Opcode::FPExt, h, TypeId::F64);
            fb.ret(&[y]);
            fb.finish();
        }

        // 3. Full arithmetic, rounding, bitcast, load/store, select suite on scalar f16.
        let f_arith = declare_fn(
            &mut mb,
            "f16_arith_suite",
            vec![TypeId::F16, TypeId::F16, TypeId::F16, TypeId::PTR],
            vec![TypeId::F16],
            cc,
            feats,
            Linkage::External,
        );
        {
            let mut fb = mb.build_function(f_arith);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let c = fb.param(2);
            let p = fb.param(3);

            let c_one = fb.const_float_bits(TypeId::F16, 0x3C00);
            let c_zero = fb.const_zero(TypeId::F16);
            let v_add = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
            let v_sub = fb.binop(Opcode::FSub, InstFlags::NONE, v_add, c);
            let v_mul = fb.binop(Opcode::FMul, InstFlags::NONE, v_sub, c_one);
            let v_div = fb.binop(Opcode::FDiv, InstFlags::NONE, v_mul, b);
            let v_rem = fb.binop(Opcode::FRem, InstFlags::NONE, v_div, c);
            let v_fma = fb.fma(v_rem, b, c_zero);
            let v_sqrt = fb.unop(Opcode::FSqrt, InstFlags::NONE, v_fma);
            let v_min = fb.binop(Opcode::FMin, InstFlags::NONE, v_sqrt, a);
            let v_max = fb.binop(Opcode::FMax, InstFlags::NONE, v_min, b);
            let v_neg = fb.unop(Opcode::FNeg, InstFlags::NONE, v_max);
            let v_abs = fb.unop(Opcode::FAbs, InstFlags::NONE, v_neg);
            let v_cs = fb.binop(Opcode::FCopySign, InstFlags::NONE, v_abs, c);
            let v_ceil = fb.unop(Opcode::FCeil, InstFlags::NONE, v_cs);
            let v_floor = fb.unop(Opcode::FFloor, InstFlags::NONE, v_ceil);
            let v_trunc = fb.unop(Opcode::FTrunc, InstFlags::NONE, v_floor);
            let v_round = fb.unop(Opcode::FRound, InstFlags::NONE, v_trunc);

            fb.store(p, v_round, 2);
            let loaded = fb.load(p, TypeId::F16, 2);
            let bits = fb.cast(Opcode::Bitcast, loaded, TypeId::I16);
            let back = fb.cast(Opcode::Bitcast, bits, TypeId::F16);
            let cond = fb.fcmp(FCmpPred::Olt, back, a);
            let sel = fb.select(cond, back, a);
            fb.ret(&[sel]);
            fb.finish();
        }

        // 4. All 14 FCmp predicates + fused FCmp -> Branch.
        let f_cmp = declare_fn(
            &mut mb,
            "f16_fcmp_all",
            vec![TypeId::F16, TypeId::F16],
            vec![TypeId::I32],
            cc,
            feats,
            Linkage::External,
        );
        {
            let mut fb = mb.build_function(f_cmp);
            let entry = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(entry);
            let a = fb.param(0);
            let b = fb.param(1);
            let preds = [
                FCmpPred::Oeq,
                FCmpPred::One,
                FCmpPred::Olt,
                FCmpPred::Ole,
                FCmpPred::Ogt,
                FCmpPred::Oge,
                FCmpPred::Ord,
                FCmpPred::Ueq,
                FCmpPred::Une,
                FCmpPred::Ult,
                FCmpPred::Ule,
                FCmpPred::Ugt,
                FCmpPred::Uge,
                FCmpPred::Uno,
            ];
            let mut mask = fb.const_int(TypeId::I32, 0);
            for (bit, pred) in preds.into_iter().enumerate() {
                let c = fb.fcmp(pred, a, b);
                let z = fb.cast(Opcode::ZExt, c, TypeId::I32);
                let sh = fb.const_int(TypeId::I32, bit as u128);
                let s = fb.binop(Opcode::Shl, InstFlags::NONE, z, sh);
                mask = fb.binop(Opcode::Or, InstFlags::NONE, mask, s);
            }
            let br_cond = fb.fcmp(FCmpPred::Ogt, a, b);
            fb.branch(br_cond, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let hi_bit = fb.const_int(TypeId::I32, 1 << 16);
            let r_then = fb.binop(Opcode::Or, InstFlags::NONE, mask, hi_bit);
            fb.ret(&[r_then]);

            fb.switch_to_block(else_bb);
            fb.ret(&[mask]);
            fb.finish();
        }

        // 5. All integer <-> f16 casts (i8/i16/i32/i64/i128 signed/unsigned + sat).
        let f_casts = declare_fn(
            &mut mb,
            "f16_int_casts",
            vec![
                TypeId::I8,
                TypeId::I16,
                TypeId::I32,
                TypeId::I64,
                TypeId::I128,
            ],
            vec![TypeId::I64],
            cc,
            feats,
            Linkage::External,
        );
        {
            let mut fb = mb.build_function(f_casts);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut acc = fb.const_zero(TypeId::F16);
            for idx in 0..5 {
                let p = fb.param(idx);
                let s = fb.cast(Opcode::SIToFP, p, TypeId::F16);
                let u = fb.cast(Opcode::UIToFP, p, TypeId::F16);
                let t = fb.binop(Opcode::FAdd, InstFlags::NONE, s, u);
                acc = fb.binop(Opcode::FAdd, InstFlags::NONE, acc, t);
            }
            let mut out = fb.const_int(TypeId::I64, 0);
            for dst_ty in [TypeId::I8, TypeId::I16, TypeId::I32, TypeId::I64] {
                for op in [
                    Opcode::FPToSI,
                    Opcode::FPToUI,
                    Opcode::FPToSISat,
                    Opcode::FPToUISat,
                ] {
                    let v = fb.cast(op, acc, dst_ty);
                    let w = if dst_ty == TypeId::I64 {
                        v
                    } else {
                        fb.cast(Opcode::ZExt, v, TypeId::I64)
                    };
                    out = fb.binop(Opcode::Add, InstFlags::NONE, out, w);
                }
            }
            for op in [
                Opcode::FPToSI,
                Opcode::FPToUI,
                Opcode::FPToSISat,
                Opcode::FPToUISat,
            ] {
                let v128 = fb.cast(op, acc, TypeId::I128);
                let lo = fb.cast(Opcode::Trunc, v128, TypeId::I64);
                out = fb.binop(Opcode::Add, InstFlags::NONE, out, lo);
            }
            fb.ret(&[out]);
            fb.finish();
        }

        // 6. Many f16 args (spills to stack on both Win64 [>4] and SysV64 [>8]) + direct/indirect call.
        let many_sig = Signature::new(vec![TypeId::F16; 10], vec![TypeId::F16], cc);
        let f_many = declare_fn(
            &mut mb,
            "f16_many_args",
            vec![TypeId::F16; 10],
            vec![TypeId::F16],
            cc,
            feats,
            Linkage::External,
        );
        {
            let mut fb = mb.build_function(f_many);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut sum = fb.param(0);
            for i in 1..10 {
                let pi = fb.param(i);
                sum = fb.binop(Opcode::FAdd, InstFlags::NONE, sum, pi);
            }
            fb.ret(&[sum]);
            fb.finish();
        }

        let f_caller = declare_fn(
            &mut mb,
            "f16_caller_pair",
            vec![TypeId::F16; 10],
            vec![TypeId::F16, TypeId::F16],
            cc,
            feats,
            Linkage::External,
        );
        {
            let mut fb = mb.build_function(f_caller);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let args: Vec<ValueId> = (0..10).map(|i| fb.param(i)).collect();
            let r_dir = fb.call(f_many, &args, TypeId::F16, None, None).unwrap();
            let fn_ptr = fb.addr_of_func(f_many);
            let r_ind = fb
                .indirect_call(fn_ptr, many_sig, &args, None, None)
                .unwrap();
            fb.ret(&[r_dir, r_ind]);
            fb.finish();
        }

        let ir = mb.finish();
        let (compiled, _obj) = compile_and_write_object(&ir);

        let rt32_bytes = &compiled
            .functions
            .iter()
            .find(|c| c.func == f_rt32)
            .expect("f_rt32 compiled")
            .bytes;
        // VEX.128.66.0F38.W0 13 (`vcvtph2ps`) and VEX.128.66.0F3A.W0 1D (`vcvtps2ph`).
        let has_vcvtph2ps = rt32_bytes
            .windows(4)
            .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 2 && w[2] == 0x79 && w[3] == 0x13);
        let has_vcvtps2ph = rt32_bytes
            .windows(4)
            .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 3 && w[2] == 0x79 && w[3] == 0x1D);
        if expect_f16c {
            assert!(
                has_vcvtps2ph && has_vcvtph2ps,
                "{triple} v3 must emit hardware F16C vcvtps2ph and vcvtph2ps"
            );
        } else {
            assert!(
                !has_vcvtps2ph && !has_vcvtph2ps,
                "{triple} baseline SSE2 must not emit F16C instructions"
            );
        }
    }
}

// =============================================================================
// Native Windows x86-64 Hardware Execution Tests
// =============================================================================

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win64_exec {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};
    use wz_ir::ICmpPred;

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
            "wz_x86_64_scalar_f16_{}_{}_{}",
            tag,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        TempDirGuard(dir)
    }

    fn compile_link_and_run_win64(tag: &str, ir: &Module) -> i32 {
        let (_compiled, coff) = compile_and_write_object(ir);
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
            String::from_utf8_lossy(&link.stderr),
        );

        let run = Command::new(&exe_path)
            .output()
            .expect("execute linked f16 test binary");
        run.status.code().expect("exit code")
    }

    fn emit_check_eq32(
        fb: &mut wz_ir::FunctionBuilder<'_>,
        fail_ptr: ValueId,
        fail_bb: wz_ir::BlockId,
        got: ValueId,
        expected: u32,
        code: u32,
    ) {
        let next = fb.create_block();
        let err = fb.create_block();
        let exp_v = fb.const_int(TypeId::I32, u128::from(expected));
        let ok = fb.icmp(ICmpPred::Eq, got, exp_v);
        fb.branch(ok, next, err);
        fb.switch_to_block(err);
        let c = fb.const_int(TypeId::I32, u128::from(code));
        fb.store(fail_ptr, c, 4);
        fb.jump(fail_bb);
        fb.switch_to_block(next);
    }

    fn emit_check_eq32_vals(
        fb: &mut wz_ir::FunctionBuilder<'_>,
        fail_ptr: ValueId,
        fail_bb: wz_ir::BlockId,
        a: ValueId,
        b: ValueId,
        code: u32,
    ) {
        let next = fb.create_block();
        let err = fb.create_block();
        let ok = fb.icmp(ICmpPred::Eq, a, b);
        fb.branch(ok, next, err);
        fb.switch_to_block(err);
        let c = fb.const_int(TypeId::I32, u128::from(code));
        fb.store(fail_ptr, c, 4);
        fb.jump(fail_bb);
        fb.switch_to_block(next);
    }

    fn build_conv_helpers(
        mb: &mut ModuleBuilder,
        suffix: &str,
        feats: X86_64Features,
    ) -> (FuncId, FuncId, FuncId, FuncId) {
        // h (u16 in i32) -> f32 bits (i32)
        let f_h2f = declare_fn(
            mb,
            &format!("h2f_{suffix}"),
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Win64,
            feats,
            Linkage::Internal,
        );
        {
            let mut fb = mb.build_function(f_h2f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let h16 = fb.cast(Opcode::Trunc, fb.param(0), TypeId::I16);
            let hf = fb.cast(Opcode::Bitcast, h16, TypeId::F16);
            let f = fb.cast(Opcode::FPExt, hf, TypeId::F32);
            let bits = fb.cast(Opcode::Bitcast, f, TypeId::I32);
            fb.ret(&[bits]);
            fb.finish();
        }

        // f32 bits (i32) -> h (u16 zero-extended to i32)
        let f_f2h = declare_fn(
            mb,
            &format!("f2h_{suffix}"),
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Win64,
            feats,
            Linkage::Internal,
        );
        {
            let mut fb = mb.build_function(f_f2h);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let f = fb.cast(Opcode::Bitcast, fb.param(0), TypeId::F32);
            let hf = fb.cast(Opcode::FPTrunc, f, TypeId::F16);
            let h16 = fb.cast(Opcode::Bitcast, hf, TypeId::I16);
            let h32 = fb.cast(Opcode::ZExt, h16, TypeId::I32);
            fb.ret(&[h32]);
            fb.finish();
        }

        // h (u16 in i32) -> f64 bits (i64)
        let f_h2d = declare_fn(
            mb,
            &format!("h2d_{suffix}"),
            vec![TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Win64,
            feats,
            Linkage::Internal,
        );
        {
            let mut fb = mb.build_function(f_h2d);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let h16 = fb.cast(Opcode::Trunc, fb.param(0), TypeId::I16);
            let hf = fb.cast(Opcode::Bitcast, h16, TypeId::F16);
            let d = fb.cast(Opcode::FPExt, hf, TypeId::F64);
            let bits = fb.cast(Opcode::Bitcast, d, TypeId::I64);
            fb.ret(&[bits]);
            fb.finish();
        }

        // f64 bits (i64) -> h (u16 zero-extended to i32)
        let f_d2h = declare_fn(
            mb,
            &format!("d2h_{suffix}"),
            vec![TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Win64,
            feats,
            Linkage::Internal,
        );
        {
            let mut fb = mb.build_function(f_d2h);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let d = fb.cast(Opcode::Bitcast, fb.param(0), TypeId::F64);
            let hf = fb.cast(Opcode::FPTrunc, d, TypeId::F16);
            let h16 = fb.cast(Opcode::Bitcast, hf, TypeId::I16);
            let h32 = fb.cast(Opcode::ZExt, h16, TypeId::I32);
            fb.ret(&[h32]);
            fb.finish();
        }

        (f_h2f, f_f2h, f_h2d, f_d2h)
    }

    /// Exhaustively validates all 65,536 `u16` values (`0x0000..=0xFFFF`) for:
    /// - `f16 -> f32 -> f16` and `f16 -> f64 -> f16` exact round-trip on baseline SSE2,
    /// - bit-for-bit equality between baseline SSE2 software converter and hardware F16C
    ///   (`vcvtph2ps`/`vcvtps2ph`) on hosts supporting `f16c`,
    /// - exact IEEE-754 RNE tie-to-even subnormal/normal/overflow/NaN `f32 -> f16` boundaries,
    /// - exact single-rounded `f64 -> f16` double-rounding killer inputs.
    #[test]
    fn win64_live_exec_f16_exhaustive_65536_and_double_rounding() {
        let host_f16c = std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("avx");
        let base_feats = X86_64Features::baseline();
        let v3_feats = X86_64Features::x86_64_v3();

        let target = target_with_features("x86_64-pc-windows-msvc", base_feats);
        let mut mb = ModuleBuilder::new(target);

        let (h2f_sse2, f2h_sse2, h2d_sse2, d2h_sse2) =
            build_conv_helpers(&mut mb, "sse2", base_feats);
        let hw_helpers = if host_f16c {
            Some(build_conv_helpers(&mut mb, "v3", v3_feats))
        } else {
            None
        };

        let f_main = declare_fn(
            &mut mb,
            "main",
            vec![],
            vec![TypeId::I32],
            CallingConv::Win64,
            base_feats,
            Linkage::External,
        );
        {
            let mut fb = mb.build_function(f_main);
            let entry = fb.create_block();
            let loop_hdr = fb.create_block();
            let loop_body = fb.create_block();
            let after_loop = fb.create_block();
            let fail = fb.create_block();

            fb.switch_to_block(entry);
            let fail_slot = fb.create_slot(4, 4);
            let fail_ptr = fb.addr_of_slot(fail_slot);
            let c0 = fb.const_int(TypeId::I32, 0);
            fb.store(fail_ptr, c0, 4);
            fb.jump(loop_hdr);

            // Exhaustive loop: `h in 0..65536`.
            fb.switch_to_block(loop_hdr);
            let (h_phi_inst, h) = fb.phi(TypeId::I32, &[(entry, c0)]);
            let c_limit = fb.const_int(TypeId::I32, 65536);
            let in_bounds = fb.icmp(ICmpPred::Ult, h, c_limit);
            fb.branch(in_bounds, loop_body, after_loop);

            fb.switch_to_block(loop_body);
            // Expected roundtrip: `h` for non-NaN, `h | 0x0200` (quieted) for NaN.
            let c_abs_m = fb.const_int(TypeId::I32, 0x7FFF);
            let c_inf = fb.const_int(TypeId::I32, 0x7C00);
            let c_qbit = fb.const_int(TypeId::I32, 0x0200);
            let h_abs = fb.binop(Opcode::And, InstFlags::NONE, h, c_abs_m);
            let is_nan = fb.icmp(ICmpPred::Ugt, h_abs, c_inf);
            let h_quiet = fb.binop(Opcode::Or, InstFlags::NONE, h, c_qbit);
            let exp_rt = fb.select(is_nan, h_quiet, h);

            // 1. Baseline SSE2: f16 -> f32 -> f16 and f16 -> f64 -> f16.
            let f32_sse2 = fb.call(h2f_sse2, &[h], TypeId::I32, None, None).unwrap();
            let rt32_sse2 = fb.call(f2h_sse2, &[f32_sse2], TypeId::I32, None, None).unwrap();
            emit_check_eq32_vals(&mut fb, fail_ptr, fail, rt32_sse2, exp_rt, 1);

            let f64_sse2 = fb.call(h2d_sse2, &[h], TypeId::I64, None, None).unwrap();
            let rt64_sse2 = fb.call(d2h_sse2, &[f64_sse2], TypeId::I32, None, None).unwrap();
            emit_check_eq32_vals(&mut fb, fail_ptr, fail, rt64_sse2, exp_rt, 2);

            // 2. Hardware F16C bit-exact parity across all 65,536 values.
            if let Some((h2f_v3, f2h_v3, _h2d_v3, d2h_v3)) = hw_helpers {
                let f32_v3 = fb.call(h2f_v3, &[h], TypeId::I32, None, None).unwrap();
                emit_check_eq32_vals(&mut fb, fail_ptr, fail, f32_sse2, f32_v3, 3);
                let rt32_v3 = fb.call(f2h_v3, &[f32_v3], TypeId::I32, None, None).unwrap();
                emit_check_eq32_vals(&mut fb, fail_ptr, fail, rt32_sse2, rt32_v3, 4);
                let rt64_v3 = fb.call(d2h_v3, &[f64_sse2], TypeId::I32, None, None).unwrap();
                emit_check_eq32_vals(&mut fb, fail_ptr, fail, rt64_sse2, rt64_v3, 5);
            }

            let c1 = fb.const_int(TypeId::I32, 1);
            let h_next = fb.binop(Opcode::Add, InstFlags::NONE, h, c1);
            let back_bb = fb.current_block();
            fb.add_phi_incoming(h_phi_inst, back_bb, h_next);
            fb.jump(loop_hdr);

            fb.switch_to_block(after_loop);

            // 3. Exact IEEE-754 RNE f32 -> f16 boundary & tie-to-even vectors.
            let f32_cases: [(u32, u32, u32); 23] = [
                (0x0000_0000, 0x0000, 100), // +0.0
                (0x8000_0000, 0x8000, 101), // -0.0
                (0x3300_0000, 0x0000, 102), // 2^-25 tie (0 vs 1 -> even 0)
                (0x3300_0001, 0x0001, 103), // 2^-25 + ulp -> min subnormal
                (0xB300_0001, 0x8001, 104), // -(2^-25 + ulp) -> -min subnormal
                (0x3380_0000, 0x0001, 105), // 2^-24 exact
                (0x33C0_0000, 0x0002, 106), // 1.5 * 2^-24 tie (1 vs 2 -> even 2)
                (0x3420_0000, 0x0002, 107), // 2.5 * 2^-24 tie (2 vs 3 -> even 2)
                (0x387F_DFFF, 0x03FF, 108), // just below subnormal->normal midpoint
                (0x387F_E000, 0x0400, 109), // exact subnormal->normal tie -> min normal
                (0x3880_0000, 0x0400, 110), // 2^-14 exact min normal
                (0x3F80_1000, 0x3C00, 111), // 1.0 + 2^-11 tie (even -> 1.0)
                (0x3F80_1001, 0x3C01, 112), // 1.0 + 2^-11 + ulp -> 1.0 + 2^-10
                (0x3F80_3000, 0x3C02, 113), // 1.0 + 3*2^-11 tie (odd -> even)
                (0x477F_E000, 0x7BFF, 114), // 65504.0 max finite
                (0x477F_EFFF, 0x7BFF, 115), // 65520.0 - ulp -> max finite
                (0x477F_F000, 0x7C00, 116), // 65520.0 tie -> +Inf
                (0xC77F_F000, 0xFC00, 117), // -65520.0 tie -> -Inf
                (1e20f32.to_bits(), 0x7C00, 118), // huge finite -> +Inf
                (0x7F80_0000, 0x7C00, 119), // +Inf
                (0xFF80_0000, 0xFC00, 120), // -Inf
                (0x7F80_0001, 0x7E00, 121), // sNaN -> quiet NaN
                (0xFFC0_2000, 0xFE01, 122), // -qNaN with payload
            ];
            for (in_bits, exp_h, code) in f32_cases {
                let v = fb.const_int(TypeId::I32, u128::from(in_bits));
                let got = fb.call(f2h_sse2, &[v], TypeId::I32, None, None).unwrap();
                emit_check_eq32(&mut fb, fail_ptr, fail, got, exp_h, code);
                if let Some((_, f2h_v3, _, _)) = hw_helpers {
                    let got_v3 = fb.call(f2h_v3, &[v], TypeId::I32, None, None).unwrap();
                    emit_check_eq32(&mut fb, fail_ptr, fail, got_v3, exp_h, code + 100);
                }
            }

            // 4. Exact single-rounded f64 -> f16 (double-rounding killer cases).
            let f64_cases: [(u64, u32, u32); 10] = [
                (
                    (1.0_f64 + 2.0_f64.powi(-10) + 2.0_f64.powi(-11) - 2.0_f64.powi(-35)).to_bits(),
                    0x3C01,
                    300,
                ),
                (
                    (1.0_f64 + 2.0_f64.powi(-11) + 2.0_f64.powi(-52)).to_bits(),
                    0x3C01,
                    301,
                ),
                ((65520.0_f64 - 2.0_f64.powi(-30)).to_bits(), 0x7BFF, 302),
                (65520.0_f64.to_bits(), 0x7C00, 303),
                (
                    (2.0_f64.powi(-25) + 2.0_f64.powi(-53)).to_bits(),
                    0x0001,
                    304,
                ),
                (2.0_f64.powi(-25).to_bits(), 0x0000, 305),
                ((-0.0_f64).to_bits(), 0x8000, 306),
                (f64::INFINITY.to_bits(), 0x7C00, 307),
                (f64::NEG_INFINITY.to_bits(), 0xFC00, 308),
                (0x7FF0_0000_0000_0001, 0x7E00, 309),
            ];
            for (in_bits, exp_h, code) in f64_cases {
                let v = fb.const_int(TypeId::I64, u128::from(in_bits));
                let got = fb.call(d2h_sse2, &[v], TypeId::I32, None, None).unwrap();
                emit_check_eq32(&mut fb, fail_ptr, fail, got, exp_h, code);
                if let Some((_, _, _, d2h_v3)) = hw_helpers {
                    let got_v3 = fb.call(d2h_v3, &[v], TypeId::I32, None, None).unwrap();
                    emit_check_eq32(&mut fb, fail_ptr, fail, got_v3, exp_h, code + 50);
                }
            }

            let ok_zero = fb.const_int(TypeId::I32, 0);
            fb.ret(&[ok_zero]);

            fb.switch_to_block(fail);
            let err_code = fb.load(fail_ptr, TypeId::I32, 4);
            fb.ret(&[err_code]);
            fb.finish();
        }

        let ir = mb.finish();
        let exit = compile_link_and_run_win64("exhaustive_65536", &ir);
        assert_eq!(exit, 0, "win64 exhaustive f16 test failed at check {exit}");
    }

    fn run_ops_and_abi_tier(tag: &str, feats: X86_64Features) {
        let target = target_with_features("x86_64-pc-windows-msvc", feats);
        let mut mb = ModuleBuilder::new(target);

        // Helper: unpack f16 -> u16 in i32.
        let h_bits = |fb: &mut wz_ir::FunctionBuilder<'_>, v: ValueId| -> ValueId {
            let i16_v = fb.cast(Opcode::Bitcast, v, TypeId::I16);
            fb.cast(Opcode::ZExt, i16_v, TypeId::I32)
        };

        // 1. 6-arg Win64 f16 ABI (xmm0..xmm3 + [rsp+32] + [rsp+40] -> xmm0).
        let f_sum6 = declare_fn(
            &mut mb,
            "sum6_f16",
            vec![TypeId::F16; 6],
            vec![TypeId::F16],
            CallingConv::Win64,
            feats,
            Linkage::Internal,
        );
        {
            let mut fb = mb.build_function(f_sum6);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let s01 = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(0), fb.param(1));
            let s23 = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(2), fb.param(3));
            let s45 = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(4), fb.param(5));
            let s03 = fb.binop(Opcode::FAdd, InstFlags::NONE, s01, s23);
            let tot = fb.binop(Opcode::FAdd, InstFlags::NONE, s03, s45);
            fb.ret(&[tot]);
            fb.finish();
        }

        // 2. Mixed positional Win64 ABI: (i64, f16, i64, f16, f16, i64) -> f16.
        let f_mixed = declare_fn(
            &mut mb,
            "mixed_win64_f16",
            vec![
                TypeId::I64,
                TypeId::F16,
                TypeId::I64,
                TypeId::F16,
                TypeId::F16,
                TypeId::I64,
            ],
            vec![TypeId::F16],
            CallingConv::Win64,
            feats,
            Linkage::Internal,
        );
        {
            let mut fb = mb.build_function(f_mixed);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let f0 = fb.cast(Opcode::SIToFP, fb.param(0), TypeId::F16);
            let f1 = fb.param(1);
            let f2 = fb.cast(Opcode::SIToFP, fb.param(2), TypeId::F16);
            let f3 = fb.param(3);
            let f4 = fb.param(4);
            let f5 = fb.cast(Opcode::SIToFP, fb.param(5), TypeId::F16);
            let a = fb.binop(Opcode::FAdd, InstFlags::NONE, f0, f1);
            let b = fb.binop(Opcode::FAdd, InstFlags::NONE, f2, f3);
            let c = fb.binop(Opcode::FAdd, InstFlags::NONE, f4, f5);
            let ab = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
            let tot = fb.binop(Opcode::FAdd, InstFlags::NONE, ab, c);
            fb.ret(&[tot]);
            fb.finish();
        }

        // 3. Direct add callee for indirect call test.
        let add_sig = Signature::new(
            vec![TypeId::F16, TypeId::F16],
            vec![TypeId::F16],
            CallingConv::Win64,
        );
        let f_add2 = declare_fn(
            &mut mb,
            "add2_f16",
            vec![TypeId::F16, TypeId::F16],
            vec![TypeId::F16],
            CallingConv::Win64,
            feats,
            Linkage::Internal,
        );
        {
            let mut fb = mb.build_function(f_add2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(0), fb.param(1));
            fb.ret(&[r]);
            fb.finish();
        }

        // 4. All 14 FCmpPreds packed into bits 0..14.
        let f_fcmp14 = declare_fn(
            &mut mb,
            "fcmp14_f16",
            vec![TypeId::F16, TypeId::F16],
            vec![TypeId::I32],
            CallingConv::Win64,
            feats,
            Linkage::Internal,
        );
        {
            let mut fb = mb.build_function(f_fcmp14);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let preds = [
                FCmpPred::Oeq,
                FCmpPred::One,
                FCmpPred::Olt,
                FCmpPred::Ole,
                FCmpPred::Ogt,
                FCmpPred::Oge,
                FCmpPred::Ord,
                FCmpPred::Ueq,
                FCmpPred::Une,
                FCmpPred::Ult,
                FCmpPred::Ule,
                FCmpPred::Ugt,
                FCmpPred::Uge,
                FCmpPred::Uno,
            ];
            let mut mask = fb.const_int(TypeId::I32, 0);
            for (bit, pred) in preds.into_iter().enumerate() {
                let c = fb.fcmp(pred, a, b);
                let z = fb.cast(Opcode::ZExt, c, TypeId::I32);
                let sh = fb.const_int(TypeId::I32, bit as u128);
                let s = fb.binop(Opcode::Shl, InstFlags::NONE, z, sh);
                mask = fb.binop(Opcode::Or, InstFlags::NONE, mask, s);
            }
            fb.ret(&[mask]);
            fb.finish();
        }

        // 5. Phi loop summing `1.0f16` `n` times.
        let f_loop = declare_fn(
            &mut mb,
            "sum_loop_f16",
            vec![TypeId::I32],
            vec![TypeId::F16],
            CallingConv::Win64,
            feats,
            Linkage::Internal,
        );
        {
            let mut fb = mb.build_function(f_loop);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let done = fb.create_block();
            fb.switch_to_block(entry);
            let n = fb.param(0);
            let i0 = fb.const_int(TypeId::I32, 0);
            let acc0 = fb.const_zero(TypeId::F16);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i_v) = fb.phi(TypeId::I32, &[(entry, i0)]);
            let (a_phi, a_v) = fb.phi(TypeId::F16, &[(entry, acc0)]);
            let cond = fb.icmp(ICmpPred::Slt, i_v, n);
            fb.branch(cond, body, done);

            fb.switch_to_block(body);
            let one_i = fb.const_int(TypeId::I32, 1);
            let one_f = fb.const_float_bits(TypeId::F16, 0x3C00);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_v, one_i);
            let a_next = fb.binop(Opcode::FAdd, InstFlags::NONE, a_v, one_f);
            fb.add_phi_incoming(i_phi, body, i_next);
            fb.add_phi_incoming(a_phi, body, a_next);
            fb.jump(hdr);

            fb.switch_to_block(done);
            fb.ret(&[a_v]);
            fb.finish();
        }

        let f_main = declare_fn(
            &mut mb,
            "main",
            vec![],
            vec![TypeId::I32],
            CallingConv::Win64,
            feats,
            Linkage::External,
        );
        {
            let mut fb = mb.build_function(f_main);
            let entry = fb.create_block();
            let fail = fb.create_block();
            fb.switch_to_block(entry);

            let fail_slot = fb.create_slot(4, 4);
            let fail_ptr = fb.addr_of_slot(fail_slot);
            let c0 = fb.const_int(TypeId::I32, 0);
            fb.store(fail_ptr, c0, 4);

            let f_p0 = fb.const_zero(TypeId::F16);
            let f_n0 = fb.const_float_bits(TypeId::F16, 0x8000);
            let f_1 = fb.const_float_bits(TypeId::F16, 0x3C00);
            let f_1p5 = fb.const_float_bits(TypeId::F16, 0x3E00);
            let f_n1p5 = fb.const_float_bits(TypeId::F16, 0xBE00);
            let f_2 = fb.const_float_bits(TypeId::F16, 0x4000);
            let f_2p5 = fb.const_float_bits(TypeId::F16, 0x4100);
            let f_3 = fb.const_float_bits(TypeId::F16, 0x4200);
            let f_4 = fb.const_float_bits(TypeId::F16, 0x4400);
            let f_5 = fb.const_float_bits(TypeId::F16, 0x4500);
            let f_n5 = fb.const_float_bits(TypeId::F16, 0xC500);
            let f_6 = fb.const_float_bits(TypeId::F16, 0x4600);
            let f_inf = fb.const_float_bits(TypeId::F16, 0x7C00);
            let f_ninf = fb.const_float_bits(TypeId::F16, 0xFC00);
            let f_qnan = fb.const_float_bits(TypeId::F16, 0x7E00);
            let f_snan = fb.const_float_bits(TypeId::F16, 0x7C01);

            // A. Basic arithmetic & frem.
            let r_add = fb.binop(Opcode::FAdd, InstFlags::NONE, f_1p5, f_2p5);
            let b_add = h_bits(&mut fb, r_add);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_add, 0x4400, 1);
            let r_sub = fb.binop(Opcode::FSub, InstFlags::NONE, f_4, f_1p5);
            let b_sub = h_bits(&mut fb, r_sub);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_sub, 0x4100, 2);
            let r_mul = fb.binop(Opcode::FMul, InstFlags::NONE, f_1p5, f_2);
            let b_mul = h_bits(&mut fb, r_mul);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_mul, 0x4200, 3);
            let r_div = fb.binop(Opcode::FDiv, InstFlags::NONE, f_3, f_2);
            let b_div = h_bits(&mut fb, r_div);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_div, 0x3E00, 4);
            let r_rem1 = fb.binop(Opcode::FRem, InstFlags::NONE, f_5, f_2);
            let b_rem1 = h_bits(&mut fb, r_rem1);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_rem1, 0x3C00, 5);
            let r_rem2 = fb.binop(Opcode::FRem, InstFlags::NONE, f_n5, f_2);
            let b_rem2 = h_bits(&mut fb, r_rem2);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_rem2, 0xBC00, 6);

            // B. Single-rounded FMA exact cancellation:
            // (1 + 2^-10) * (1 + 2^-10) - (1 + 2^-9) == 2^-20 == 0x0010 (unfused gives 0x0000!).
            let f_a = fb.const_float_bits(TypeId::F16, 0x3C01);
            let f_c = fb.const_float_bits(TypeId::F16, 0xBC02);
            let r_fma = fb.fma(f_a, f_a, f_c);
            let b_fma = h_bits(&mut fb, r_fma);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_fma, 0x0010, 10);

            // C. FSqrt.
            let r_sq4 = fb.unop(Opcode::FSqrt, InstFlags::NONE, f_4);
            let b_sq4 = h_bits(&mut fb, r_sq4);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_sq4, 0x4000, 11);
            let r_sq2 = fb.unop(Opcode::FSqrt, InstFlags::NONE, f_2);
            let b_sq2 = h_bits(&mut fb, r_sq2);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_sq2, 0x3DA8, 12);
            let r_sqn0 = fb.unop(Opcode::FSqrt, InstFlags::NONE, f_n0);
            let b_sqn0 = h_bits(&mut fb, r_sqn0);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_sqn0, 0x8000, 13);

            // D. FNeg, FAbs, FCopySign (including exact sNaN payload preservation).
            let r_neg = fb.unop(Opcode::FNeg, InstFlags::NONE, f_snan);
            let b_neg = h_bits(&mut fb, r_neg);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_neg, 0xFC01, 20);
            let r_abs = fb.unop(Opcode::FAbs, InstFlags::NONE, r_neg);
            let b_abs = h_bits(&mut fb, r_abs);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_abs, 0x7C01, 21);
            let r_cs = fb.binop(Opcode::FCopySign, InstFlags::NONE, f_snan, f_n0);
            let b_cs = h_bits(&mut fb, r_cs);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_cs, 0xFC01, 22);

            // E. FMin, FMax (signed zero + NaN).
            let r_minz = fb.binop(Opcode::FMin, InstFlags::NONE, f_p0, f_n0);
            let b_minz = h_bits(&mut fb, r_minz);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_minz, 0x8000, 23);
            let r_maxz = fb.binop(Opcode::FMax, InstFlags::NONE, f_n0, f_p0);
            let b_maxz = h_bits(&mut fb, r_maxz);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_maxz, 0x0000, 24);
            let r_minnan = fb.binop(Opcode::FMin, InstFlags::NONE, f_qnan, f_1p5);
            let b_minnan = h_bits(&mut fb, r_minnan);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_minnan, 0x3E00, 25);
            let r_maxnan = fb.binop(Opcode::FMax, InstFlags::NONE, f_1p5, f_qnan);
            let b_maxnan = h_bits(&mut fb, r_maxnan);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_maxnan, 0x3E00, 26);

            // F. FCeil, FFloor, FTrunc, FRound.
            let r_ceil = fb.unop(Opcode::FCeil, InstFlags::NONE, f_1p5);
            let b_ceil = h_bits(&mut fb, r_ceil);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_ceil, 0x4000, 30);
            let r_floor = fb.unop(Opcode::FFloor, InstFlags::NONE, f_n1p5);
            let b_floor = h_bits(&mut fb, r_floor);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_floor, 0xC000, 31);
            let r_trunc = fb.unop(Opcode::FTrunc, InstFlags::NONE, f_n1p5);
            let b_trunc = h_bits(&mut fb, r_trunc);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_trunc, 0xBC00, 32);
            let r_round = fb.unop(Opcode::FRound, InstFlags::NONE, f_2p5);
            let b_round = h_bits(&mut fb, r_round);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_round, 0x4200, 33);

            // G. FCmp all 14 predicates + fused FCmp->Select + fused FCmp->Branch.
            let m_lt = fb
                .call(f_fcmp14, &[f_1, f_2], TypeId::I32, None, None)
                .unwrap();
            emit_check_eq32(&mut fb, fail_ptr, fail, m_lt, 0x074E, 40);
            let m_ez = fb
                .call(f_fcmp14, &[f_n0, f_p0], TypeId::I32, None, None)
                .unwrap();
            emit_check_eq32(&mut fb, fail_ptr, fail, m_ez, 0x14E9, 41);
            let m_un = fb
                .call(f_fcmp14, &[f_qnan, f_1], TypeId::I32, None, None)
                .unwrap();
            emit_check_eq32(&mut fb, fail_ptr, fail, m_un, 0x3F80, 42);

            let c_sel = fb.fcmp(FCmpPred::Olt, f_1p5, f_2p5);
            let r_sel = fb.select(c_sel, f_5, f_6);
            let b_sel = h_bits(&mut fb, r_sel);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_sel, 0x4500, 43);

            // H. Phi loop: 10 * 1.0f16 == 10.0f16 (0x4900).
            let c10 = fb.const_int(TypeId::I32, 10);
            let r_loop = fb
                .call(f_loop, &[c10], TypeId::F16, None, None)
                .unwrap();
            let b_loop = h_bits(&mut fb, r_loop);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_loop, 0x4900, 44);

            // I. Packed 2-byte Load/Store array (verifies no 4-byte overwrite of adjacent f16s).
            let arr_slot = fb.create_slot(8, 2);
            let p0 = fb.addr_of_slot(arr_slot);
            let off2 = fb.const_int(TypeId::I64, 2);
            let off4 = fb.const_int(TypeId::I64, 4);
            let off6 = fb.const_int(TypeId::I64, 6);
            let p1 = fb.ptr_offset(p0, off2);
            let p2 = fb.ptr_offset(p0, off4);
            let p3 = fb.ptr_offset(p0, off6);
            fb.store(p0, f_1, 2);
            fb.store(p1, f_2, 2);
            fb.store(p2, f_3, 2);
            fb.store(p3, f_4, 2);
            let l0 = fb.load(p0, TypeId::F16, 2);
            let l1 = fb.load(p1, TypeId::F16, 2);
            let l2 = fb.load(p2, TypeId::F16, 2);
            let l3 = fb.load(p3, TypeId::F16, 2);
            let bl0 = h_bits(&mut fb, l0);
            let bl1 = h_bits(&mut fb, l1);
            let bl2 = h_bits(&mut fb, l2);
            let bl3 = h_bits(&mut fb, l3);
            emit_check_eq32(&mut fb, fail_ptr, fail, bl0, 0x3C00, 50);
            emit_check_eq32(&mut fb, fail_ptr, fail, bl1, 0x4000, 51);
            emit_check_eq32(&mut fb, fail_ptr, fail, bl2, 0x4200, 52);
            emit_check_eq32(&mut fb, fail_ptr, fail, bl3, 0x4400, 53);

            // J. Int <-> f16 casts (including ties, overflow to Inf, and saturating casts).
            let i_65519 = fb.const_int(TypeId::I32, 65519);
            let i_65520 = fb.const_int(TypeId::I32, 65520);
            let i_n32768 = fb.const_int(TypeId::I16, (-32768i16) as u16 as u128);
            let i128_42 = fb.const_int(TypeId::I128, 42);
            let h_65519 = fb.cast(Opcode::UIToFP, i_65519, TypeId::F16);
            let h_65520 = fb.cast(Opcode::UIToFP, i_65520, TypeId::F16);
            let h_n32768 = fb.cast(Opcode::SIToFP, i_n32768, TypeId::F16);
            let h_42 = fb.cast(Opcode::SIToFP, i128_42, TypeId::F16);
            let b_65519 = h_bits(&mut fb, h_65519);
            let b_65520 = h_bits(&mut fb, h_65520);
            let b_n32768 = h_bits(&mut fb, h_n32768);
            let b_42 = h_bits(&mut fb, h_42);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_65519, 0x7BFF, 60);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_65520, 0x7C00, 61);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_n32768, 0xF800, 62);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_42, 0x5140, 63); // 42 = 1.3125 * 32 -> (20<<10)|0x140 = 0x5140

            let si_42 = fb.cast(Opcode::FPToSI, h_42, TypeId::I32);
            emit_check_eq32(&mut fb, fail_ptr, fail, si_42, 42, 64);
            let sat_inf_i8 = fb.cast(Opcode::FPToSISat, f_inf, TypeId::I8);
            let sat_inf_z = fb.cast(Opcode::ZExt, sat_inf_i8, TypeId::I32);
            emit_check_eq32(&mut fb, fail_ptr, fail, sat_inf_z, 127, 65);
            let sat_ninf_u16 = fb.cast(Opcode::FPToUISat, f_ninf, TypeId::I16);
            let sat_ninf_z = fb.cast(Opcode::ZExt, sat_ninf_u16, TypeId::I32);
            emit_check_eq32(&mut fb, fail_ptr, fail, sat_ninf_z, 0, 66);
            let sat_nan_i32 = fb.cast(Opcode::FPToSISat, f_qnan, TypeId::I32);
            emit_check_eq32(&mut fb, fail_ptr, fail, sat_nan_i32, 0, 67);
            let u128_42 = fb.cast(Opcode::FPToUISat, h_42, TypeId::I128);
            let u128_lo = fb.cast(Opcode::Trunc, u128_42, TypeId::I32);
            emit_check_eq32(&mut fb, fail_ptr, fail, u128_lo, 42, 68);

            // K. Win64 ABI: 6 f16 args (xmm0..3 + stack [rsp+32],[rsp+40]) -> 21.0 (0x4D40).
            let r_s6 = fb
                .call(f_sum6, &[f_1, f_2, f_3, f_4, f_5, f_6], TypeId::F16, None, None)
                .unwrap();
            let b_s6 = h_bits(&mut fb, r_s6);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_s6, 0x4D40, 70);

            // L. Win64 mixed positional ABI: (1, 2.0, 3, 4.0, 5.0, 6) -> 21.0 (0x4D40).
            let i64_1 = fb.const_int(TypeId::I64, 1);
            let i64_3 = fb.const_int(TypeId::I64, 3);
            let i64_6 = fb.const_int(TypeId::I64, 6);
            let r_mix = fb
                .call(
                    f_mixed,
                    &[i64_1, f_2, i64_3, f_4, f_5, i64_6],
                    TypeId::F16,
                    None,
                    None,
                )
                .unwrap();
            let b_mix = h_bits(&mut fb, r_mix);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_mix, 0x4D40, 71);

            // M. Indirect call taking & returning f16: 1.5 + 2.5 == 4.0 (0x4400).
            let p_add2 = fb.addr_of_func(f_add2);
            let r_ind = fb
                .indirect_call(p_add2, add_sig, &[f_1p5, f_2p5], None, None)
                .unwrap();
            let b_ind = h_bits(&mut fb, r_ind);
            emit_check_eq32(&mut fb, fail_ptr, fail, b_ind, 0x4400, 72);

            let ok_zero = fb.const_int(TypeId::I32, 0);
            fb.ret(&[ok_zero]);

            fb.switch_to_block(fail);
            let err_code = fb.load(fail_ptr, TypeId::I32, 4);
            fb.ret(&[err_code]);
            fb.finish();
        }

        let ir = mb.finish();
        let exit = compile_link_and_run_win64(tag, &ir);
        assert_eq!(exit, 0, "win64 f16 ops/ABI ({tag}) failed at check {exit}");
    }

    #[test]
    fn win64_live_exec_f16_ops_and_abi() {
        run_ops_and_abi_tier("baseline_sse2", X86_64Features::baseline());
        if std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("avx")
        {
            run_ops_and_abi_tier("x86_64_v3_f16c", X86_64Features::x86_64_v3());
        }
    }
}
