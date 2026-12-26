//! Live Windows x86-64 hardware execution tests for `cmovcc` inline assembly
//! (covering the exact `cmov` / `crypto-bigint` inline-asm templates, `in(reg_byte)`
//! upper-bit isolation, `inlateout(reg)`, `inout(reg)` aliasing safety, and
//! memory-source `cmovcc`).

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, ICmpPred, InstFlags, Linkage, Module, ModuleBuilder,
    Opcode, TypeId, verify_module,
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
        "wz_x86_64_cmov_asm_{}_{}_{}",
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
        String::from_utf8_lossy(&link.stderr)
    );

    let run = Command::new(&exe_path).output().expect("execute test.exe");
    run.status.code().expect("exit code")
}

#[test]
fn win64_inline_asm_cmov_and_cmoveq_live_exec() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // 1. `cmovz_u64(dst, src, cond_u8) -> u64`: exact `cmov-0.5.4` template for u64.
    let cmovz64 = mb.declare_function(
        "cmovz_u64",
        vec![TypeId::I64, TypeId::I64, TypeId::I8],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(cmovz64);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let dst = fb.param(0);
        let src = fb.param(1);
        let cond = fb.param(2);
        let out = fb
            .inline_asm(
                AsmData {
                    template: "test {0}, {0}\ncmovz {1:r}, {2:r}".to_owned(),
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "X86(reg_byte)".to_owned(),
                            value: cond,
                        },
                        AsmOperandKind::InLateOut {
                            constraint: "X86(reg)".to_owned(),
                            in_value: dst,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "X86(reg)".to_owned(),
                            value: src,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        fb.ret(&[out]);
        fb.finish();
    }

    // 2. `cmovnz_u32(dst, src, cond_u8) -> u32`: exact `cmov-0.5.4` template for u32.
    let cmovnz32 = mb.declare_function(
        "cmovnz_u32",
        vec![TypeId::I32, TypeId::I32, TypeId::I8],
        vec![TypeId::I32],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(cmovnz32);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let dst = fb.param(0);
        let src = fb.param(1);
        let cond = fb.param(2);
        let out = fb
            .inline_asm(
                AsmData {
                    template: "test {0}, {0}\ncmovnz {1:e}, {2:e}".to_owned(),
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "X86(reg_byte)".to_owned(),
                            value: cond,
                        },
                        AsmOperandKind::InLateOut {
                            constraint: "X86(reg)".to_owned(),
                            in_value: dst,
                            out_ty: TypeId::I32,
                        },
                        AsmOperandKind::In {
                            constraint: "X86(reg)".to_owned(),
                            value: src,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I32,
            )
            .unwrap();
        fb.ret(&[out]);
        fb.finish();
    }

    // 3. `cmoveq_u16(lhs, rhs, input, dst) -> u16`: exact `cmov-0.5.4` `CmovEq` template for u16
    // (`xor {0:x}, {1:x}; cmovz {2:e}, {3:e}` with `inout(reg) lhs => _`).
    let cmoveq16 = mb.declare_function(
        "cmoveq_u16",
        vec![TypeId::I16, TypeId::I16, TypeId::I16, TypeId::I16],
        vec![TypeId::I16],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(cmoveq16);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let lhs = fb.param(0);
        let rhs = fb.param(1);
        let input = fb.param(2);
        let dst = fb.param(3);
        let tok = fb
            .inline_asm(
                AsmData {
                    template: "xor {0:x}, {1:x}\ncmovz {2:e}, {3:e}".to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "X86(reg)".to_owned(),
                            in_value: lhs,
                            out_ty: TypeId::I16,
                        },
                        AsmOperandKind::In {
                            constraint: "X86(reg)".to_owned(),
                            value: rhs,
                        },
                        AsmOperandKind::InLateOut {
                            constraint: "X86(reg)".to_owned(),
                            in_value: dst,
                            out_ty: TypeId::I16,
                        },
                        AsmOperandKind::In {
                            constraint: "X86(reg)".to_owned(),
                            value: input,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::TOKEN,
            )
            .unwrap();
        let out = fb.extract_result(tok, 1);
        fb.ret(&[out]);
        fb.finish();
    }

    // 4. `cmovl_mem(a, b, fallback, ptr) -> u64`: signed `cmovl` with memory operand `[ptr + 8]`.
    let cmovl_mem = mb.declare_function(
        "cmovl_mem",
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(cmovl_mem);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let fallback = fb.param(2);
        let ptr = fb.param(3);
        let out = fb
            .inline_asm(
                AsmData {
                    template: "cmp {0:r}, {1:r}\ncmovl {2:r}, qword ptr [{3:r} + 8]".to_owned(),
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "X86(reg)".to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In {
                            constraint: "X86(reg)".to_owned(),
                            value: b,
                        },
                        AsmOperandKind::InLateOut {
                            constraint: "X86(reg)".to_owned(),
                            in_value: fallback,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "X86(reg)".to_owned(),
                            value: ptr,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        fb.ret(&[out]);
        fb.finish();
    }

    // `main() -> i32`: returns 0 iff every check passes, else failing test index (1..=N).
    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut fb = mb.build_function(main_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);

        let a64 = fb.const_int(TypeId::I64, 0x1111_2222_3333_4444);
        let b64 = fb.const_int(TypeId::I64, 0xAAAA_BBBB_CCCC_DDDD);
        let z8 = fb.const_int(TypeId::I8, 0);
        let nz8 = fb.const_int(TypeId::I8, 1);

        // Check 1: cmovz_u64(a, b, 0) == b
        let r1 = fb.call(cmovz64, &[a64, b64, z8], TypeId::I64, None, None).unwrap();
        let ok1 = fb.icmp(ICmpPred::Eq, r1, b64);

        // Check 2: cmovz_u64(a, b, 1) == a
        let r2 = fb.call(cmovz64, &[a64, b64, nz8], TypeId::I64, None, None).unwrap();
        let ok2 = fb.icmp(ICmpPred::Eq, r2, a64);

        // Check 3: cmovnz_u32(0x1234, 0x5678, 0) == 0x1234 and with 1 == 0x5678
        let a32 = fb.const_int(TypeId::I32, 0x1234_5678);
        let b32 = fb.const_int(TypeId::I32, 0x9ABC_DEF0);
        let r3a = fb.call(cmovnz32, &[a32, b32, z8], TypeId::I32, None, None).unwrap();
        let r3b = fb.call(cmovnz32, &[a32, b32, nz8], TypeId::I32, None, None).unwrap();
        let ok3a = fb.icmp(ICmpPred::Eq, r3a, a32);
        let ok3b = fb.icmp(ICmpPred::Eq, r3b, b32);

        // Check 4: cmoveq_u16 equal (including aliased lhs==rhs!) and unequal
        let x16 = fb.const_int(TypeId::I16, 0xBEEF);
        let y16 = fb.const_int(TypeId::I16, 0xCAFE);
        let in16 = fb.const_int(TypeId::I16, 1);
        let out16 = fb.const_int(TypeId::I16, 0);
        let r4a = fb.call(cmoveq16, &[x16, x16, in16, out16], TypeId::I16, None, None).unwrap();
        let r4b = fb.call(cmoveq16, &[x16, y16, in16, out16], TypeId::I16, None, None).unwrap();
        let ok4a = fb.icmp(ICmpPred::Eq, r4a, in16);
        let ok4b = fb.icmp(ICmpPred::Eq, r4b, out16);

        // Check 5: signed `cmovl` with memory source `[slot + 8]`
        let slot = fb.create_slot(16, 8);
        let base = fb.addr_of_slot(slot);
        let off8 = fb.const_int(TypeId::I64, 8);
        let ptr8 = fb.ptr_offset(base, off8);
        let mem_val = fb.const_int(TypeId::I64, 0x7777_8888_9999_AAAA);
        fb.store(ptr8, mem_val, 8);
        let neg5 = fb.const_int(TypeId::I64, (-5i64) as u64 as u128);
        let pos3 = fb.const_int(TypeId::I64, 3);
        let r5a = fb.call(cmovl_mem, &[neg5, pos3, a64, base], TypeId::I64, None, None).unwrap();
        let r5b = fb.call(cmovl_mem, &[pos3, neg5, a64, base], TypeId::I64, None, None).unwrap();
        let ok5a = fb.icmp(ICmpPred::Eq, r5a, mem_val);
        let ok5b = fb.icmp(ICmpPred::Eq, r5b, a64);

        let all = fb.binop(Opcode::And, InstFlags::NONE, ok1, ok2);
        let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok3a);
        let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok3b);
        let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok4a);
        let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok4b);
        let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok5a);
        let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok5b);
        let c0 = fb.const_int(TypeId::I32, 0);
        let c1 = fb.const_int(TypeId::I32, 1);
        let rc = fb.select(all, c0, c1);
        fb.ret(&[rc]);
        fb.finish();
    }

    let module = mb.finish();
    let exit = compile_and_run_win64("cmov_live", &module);
    assert_eq!(exit, 0, "live Win64 cmov inline asm execution failed");
}
