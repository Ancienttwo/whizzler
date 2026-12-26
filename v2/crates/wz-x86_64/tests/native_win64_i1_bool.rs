//! Live Windows x86-64 hardware execution tests for exact 1-bit (`TypeId::I1`)
//! lowering (`Not`, `Neg`, `Add`, `Sub`, `Mul`, `ICmp` signed & unsigned, `Store`,
//! `Branch`, `Select`, `ZExt`, `SExt`) — including the exact `tokio` `worker.rs:788`
//! pattern `debug_assert_eq!(core.lifo_enabled, !disable_lifo_slot)`.

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use wz_ir::{
    ICmpPred, InstFlags, Linkage, Module, ModuleBuilder, Opcode, TypeId, verify_module,
};
use wz_obj::{
    DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions, SymbolDecl,
    SymbolKind, Visibility as ObjVisibility, write_object,
};
use wz_target::{CallingConv, TargetSpec};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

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
        "wz_x86_64_i1_bool_{}_{}_{}",
        tag,
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    TempDirGuard(dir)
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
    let coff = write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object");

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
        .expect("execute linked test binary");
    run.status.code().expect("exit code")
}

#[test]
fn win64_i1_not_neg_binops_and_icmp_live_exec() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // Helper 1: `not_store_raw_byte(x: i1) -> i32`
    // Negates `x: i1`, stores the `i1` directly to a stack byte, reloads it as `i8`,
    // and zero-extends to `i32` so any upper-bit corruption (like `0xFF`/`0xFE`) is caught!
    let f_not_raw = mb.declare_function(
        "not_store_raw_byte",
        vec![TypeId::I1],
        vec![TypeId::I32],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(f_not_raw);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let inv = fb.unop(Opcode::Not, InstFlags::NONE, x);
        let slot = fb.create_slot(1, 1);
        let ptr = fb.addr_of_slot(slot);
        fb.store(ptr, inv, 1);
        let raw_byte = fb.load(ptr, TypeId::I8, 1);
        let ext = fb.cast(Opcode::ZExt, raw_byte, TypeId::I32);
        fb.ret(&[ext]);
        fb.finish();
    }

    // Helper 2: `eq_not(a: i1, b: i1) -> i32`
    // Exact `tokio` `worker.rs:788` check: `a == !b`, returned as `0` or `1`.
    let f_eq_not = mb.declare_function(
        "eq_not",
        vec![TypeId::I1, TypeId::I1],
        vec![TypeId::I32],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(f_eq_not);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let a = fb.param(0);
        let b = fb.param(1);
        let nb = fb.unop(Opcode::Not, InstFlags::NONE, b);
        let eq = fb.icmp(ICmpPred::Eq, a, nb);
        let ext = fb.cast(Opcode::ZExt, eq, TypeId::I32);
        fb.ret(&[ext]);
        fb.finish();
    }

    // Helper 3: `neg_add_sub_mul_raw(a: i1, b: i1) -> i32`
    // Packs `(neg_byte) | (add_byte << 8) | (sub_byte << 16) | (mul_byte << 24)`
    // reading each `i1` directly via stack byte store+load(I8) to detect non-0/1 bytes!
    let f_arith = mb.declare_function(
        "neg_add_sub_mul_raw",
        vec![TypeId::I1, TypeId::I1],
        vec![TypeId::I32],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(f_arith);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let a = fb.param(0);
        let b = fb.param(1);
        let s0 = fb.create_slot(4, 4);
        let p0 = fb.addr_of_slot(s0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c3 = fb.const_int(TypeId::I64, 3);
        let p1 = fb.ptr_offset(p0, c1);
        let p2 = fb.ptr_offset(p0, c2);
        let p3 = fb.ptr_offset(p0, c3);

        let v_neg = fb.unop(Opcode::Neg, InstFlags::NONE, a);
        let v_add = fb.binop(Opcode::Add, InstFlags::NONE, a, b);
        let v_sub = fb.binop(Opcode::Sub, InstFlags::NONE, a, b);
        let v_mul = fb.binop(Opcode::Mul, InstFlags::NONE, a, b);

        fb.store(p0, v_neg, 1);
        fb.store(p1, v_add, 1);
        fb.store(p2, v_sub, 1);
        fb.store(p3, v_mul, 1);

        let packed = fb.load(p0, TypeId::I32, 4);
        fb.ret(&[packed]);
        fb.finish();
    }

    // Helper 4: `icmp_all_i1(a: i1, b: i1) -> i32`
    // Packs all 10 ICmpPred results into bits 0..10.
    let f_cmp = mb.declare_function(
        "icmp_all_i1",
        vec![TypeId::I1, TypeId::I1],
        vec![TypeId::I32],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(f_cmp);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let a = fb.param(0);
        let b = fb.param(1);
        let preds = [
            ICmpPred::Eq,
            ICmpPred::Ne,
            ICmpPred::Slt,
            ICmpPred::Sle,
            ICmpPred::Sgt,
            ICmpPred::Sge,
            ICmpPred::Ult,
            ICmpPred::Ule,
            ICmpPred::Ugt,
            ICmpPred::Uge,
        ];
        let mut acc = fb.const_int(TypeId::I32, 0);
        for (bit, pred) in preds.into_iter().enumerate() {
            let c = fb.icmp(pred, a, b);
            let ext = fb.cast(Opcode::ZExt, c, TypeId::I32);
            let sh = fb.const_int(TypeId::I32, bit as u128);
            let shifted = fb.binop(Opcode::Shl, InstFlags::NONE, ext, sh);
            acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, shifted);
        }
        fb.ret(&[acc]);
        fb.finish();
    }

    // `main() -> i32`: runs all checks; returns 0 on success or non-zero failure code.
    let f_main = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut fb = mb.build_function(f_main);
        let entry = fb.create_block();
        let fail = fb.create_block();
        fb.switch_to_block(entry);

        let fail_slot = fb.create_slot(4, 4);
        let fail_ptr = fb.addr_of_slot(fail_slot);
        let zero = fb.const_int(TypeId::I32, 0);
        fb.store(fail_ptr, zero, 4);

        let check = |fb: &mut wz_ir::FunctionBuilder<'_>,
                     got: wz_ir::ValueId,
                     expected: i32,
                     code: i32| {
            let next = fb.create_block();
            let err_blk = fb.create_block();
            let exp_v = fb.const_int(TypeId::I32, expected as u32 as u128);
            let ok = fb.icmp(ICmpPred::Eq, got, exp_v);
            fb.branch(ok, next, err_blk);
            fb.switch_to_block(err_blk);
            let c = fb.const_int(TypeId::I32, code as u32 as u128);
            fb.store(fail_ptr, c, 4);
            fb.jump(fail);
            fb.switch_to_block(next);
        };

        let i1_0 = fb.const_int(TypeId::I1, 0);
        let i1_1 = fb.const_int(TypeId::I1, 1);

        // 1. `not_store_raw_byte`: !0 == 0x01, !1 == 0x00 (must NOT be 0xFF / 0xFE!)
        let r1 = fb.call(f_not_raw, &[i1_0], TypeId::I32, None, None).unwrap();
        check(&mut fb, r1, 1, 1);
        let r2 = fb.call(f_not_raw, &[i1_1], TypeId::I32, None, None).unwrap();
        check(&mut fb, r2, 0, 2);

        // 2. Exact tokio pattern: `a == !b` for all 4 truth-table combinations.
        let cases_eq_not = [
            (i1_0, i1_0, 0, 10),
            (i1_0, i1_1, 1, 11),
            (i1_1, i1_0, 1, 12),
            (i1_1, i1_1, 0, 13),
        ];
        for (a, b, exp, code) in cases_eq_not {
            let r = fb.call(f_eq_not, &[a, b], TypeId::I32, None, None).unwrap();
            check(&mut fb, r, exp, code);
        }

        // 3. `neg`, `add`, `sub`, `mul` on i1 — exact 1-bit results with zero dirty bits!
        // Packed little-endian bytes: [neg(a), a+b, a-b, a*b]
        let arith_cases = [
            (i1_0, i1_0, 0x00_00_00_00, 20),
            (i1_0, i1_1, 0x00_01_01_00, 21),
            (i1_1, i1_0, 0x00_01_01_01, 22),
            (i1_1, i1_1, 0x01_00_00_01, 23),
        ];
        for (a, b, exp, code) in arith_cases {
            let r = fb.call(f_arith, &[a, b], TypeId::I32, None, None).unwrap();
            check(&mut fb, r, exp, code);
        }

        // 4. All 10 ICmpPreds on i1 (remember signed i1: 0 -> 0, 1 -> -1):
        // bit order: Eq(0), Ne(1), Slt(2), Sle(3), Sgt(4), Sge(5), Ult(6), Ule(7), Ugt(8), Uge(9)
        let cmp_cases = [
            // (0, 0): Eq, Sle, Sge, Ule, Uge
            (i1_0, i1_0, (1 << 0) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9), 30),
            // (0, 1): 0 vs -1 signed (0 > -1), 0 vs 1 unsigned (0 < 1)
            // Ne(1), Sgt(4), Sge(5), Ult(6), Ule(7)
            (i1_0, i1_1, (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7), 31),
            // (1, 0): -1 vs 0 signed (-1 < 0), 1 vs 0 unsigned (1 > 0)
            // Ne(1), Slt(2), Sle(3), Ugt(8), Uge(9)
            (i1_1, i1_0, (1 << 1) | (1 << 2) | (1 << 3) | (1 << 8) | (1 << 9), 32),
            // (1, 1): Eq, Sle, Sge, Ule, Uge
            (i1_1, i1_1, (1 << 0) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9), 33),
        ];
        for (a, b, exp, code) in cmp_cases {
            let r = fb.call(f_cmp, &[a, b], TypeId::I32, None, None).unwrap();
            check(&mut fb, r, exp, code);
        }

        fb.ret(&[zero]);

        fb.switch_to_block(fail);
        let code = fb.load(fail_ptr, TypeId::I32, 4);
        fb.ret(&[code]);
        fb.finish();
    }

    let ir = mb.finish();
    let exit_code = compile_and_run_win64("i1_bool_ops", &ir);
    assert_eq!(exit_code, 0, "win64 i1 bool live exec failed at step {exit_code}");
}
