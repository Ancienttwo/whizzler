//! End-to-end AArch64 `asm_goto` / `asm_goto_with_outputs` (`Opcode::InlineAsmBr`)
//! tests through full WZIR verification, ARM64 ISel, register allocation (`verify_regalloc`),
//! machine code emission, and native Apple Silicon execution.

mod common;

use wz_arm64::enc::SymRef;
use wz_arm64::{ModuleCtx, compile_module_with_opt};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, CallingConv, InstFlags, Module, ModuleBuilder, Opcode,
    TypeId, verify_module,
};
use wz_target::{OptLevel, TargetSpec};

fn compile_checked(m: &Module, opt: OptLevel) -> wz_arm64::CompiledModule {
    verify_module(m).expect("WZIR module must verify");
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
    compile_module_with_opt(m, &ctx, opt).expect("wz-arm64 compile_module_with_opt must succeed")
}

fn build_asm_goto_module(target: TargetSpec) -> Module {
    let mut mb = ModuleBuilder::new(target);

    // 1. Fallthrough + label jump: `cbnz {0}, {1}` -> fallthrough returns 10, label returns 20.
    let f_cbnz = mb.declare_function(
        "asm_goto_cbnz",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(f_cbnz);
        let entry = fb.create_block();
        let fallthrough = fb.create_block();
        let taken = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let asm = AsmData {
            template: "cbnz {0}, {1}".to_owned(),
            operands: vec![
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                nomem: true,
                nostack: true,
                ..AsmOptions::default()
            },
        };
        fb.inline_asm_br(asm, TypeId::VOID, Some(fallthrough), &[taken]);

        fb.switch_to_block(fallthrough);
        let r10 = fb.const_int(TypeId::I64, 10);
        fb.ret(&[r10]);

        fb.switch_to_block(taken);
        let r20 = fb.const_int(TypeId::I64, 20);
        fb.ret(&[r20]);
    }

    // 2. `asm_goto_with_outputs`: single output used in BOTH fallthrough AND label successor,
    //    and merged via a phi in a join block to exercise critical-edge splitting + EdgeIn defs.
    let f_out = mb.declare_function(
        "asm_goto_with_output",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(f_out);
        let entry = fb.create_block();
        let ft = fb.create_block();
        let lbl = fb.create_block();
        let join = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let asm = AsmData {
            template: "add {0}, {1}, #7\ncbnz {1}, {2}".to_owned(),
            operands: vec![
                AsmOperandKind::Out {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                nomem: true,
                nostack: true,
                ..AsmOptions::default()
            },
        };
        let out_v = fb
            .inline_asm_br(asm, TypeId::I64, Some(ft), &[lbl])
            .1
            .expect("single output value");

        fb.switch_to_block(ft);
        let c100 = fb.const_int(TypeId::I64, 100);
        let ft_val = fb.binop(Opcode::Add, InstFlags::NONE, out_v, c100);
        fb.jump(join);

        fb.switch_to_block(lbl);
        let c200 = fb.const_int(TypeId::I64, 200);
        let lbl_val = fb.binop(Opcode::Add, InstFlags::NONE, out_v, c200);
        fb.jump(join);

        fb.switch_to_block(join);
        let (_, merged) = fb.phi(TypeId::I64, &[(ft, ft_val), (lbl, lbl_val)]);
        fb.ret(&[merged]);
    }

    // 3. `asm_goto_with_outputs` multi-output (`TypeId::TOKEN` + `ExtractResult`):
    //    both outputs live across both fallthrough and label successor.
    let f_multi = mb.declare_function(
        "asm_goto_multi_output",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(f_multi);
        let entry = fb.create_block();
        let ft = fb.create_block();
        let lbl = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let asm = AsmData {
            template: "add {0}, {2}, #3\nadd {1}, {2}, #5\ncbnz {2}, {3}".to_owned(),
            operands: vec![
                AsmOperandKind::Out {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::Out {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                nomem: true,
                nostack: true,
                ..AsmOptions::default()
            },
        };
        let tok = fb
            .inline_asm_br(asm, TypeId::TOKEN, Some(ft), &[lbl])
            .1
            .expect("token multi-output");

        fb.switch_to_block(ft);
        let a_ft = fb.extract_result(tok, 0);
        let b_ft = fb.extract_result(tok, 1);
        let sum_ft = fb.binop(Opcode::Add, InstFlags::NONE, a_ft, b_ft);
        fb.ret(&[sum_ft]);

        fb.switch_to_block(lbl);
        let a_lbl = fb.extract_result(tok, 0);
        let b_lbl = fb.extract_result(tok, 1);
        let diff_lbl = fb.binop(Opcode::Sub, InstFlags::NONE, b_lbl, a_lbl);
        let total_lbl = fb.binop(Opcode::Add, InstFlags::NONE, a_lbl, diff_lbl);
        fb.ret(&[total_lbl]);
    }

    // 4. `noreturn` label jump (`b {0}`, `fallthrough = None`, `options.noreturn = true`).
    let f_noreturn = mb.declare_function(
        "asm_goto_noreturn",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(f_noreturn);
        let entry = fb.create_block();
        let target = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let asm = AsmData {
            template: "1:\nb {0}".to_owned(),
            operands: vec![AsmOperandKind::Label(0)],
            clobbers: Vec::new(),
            options: AsmOptions {
                nomem: true,
                nostack: true,
                noreturn: true,
                ..AsmOptions::default()
            },
        };
        fb.inline_asm_br(asm, TypeId::VOID, None, &[target]);

        fb.switch_to_block(target);
        let c42 = fb.const_int(TypeId::I64, 42);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, x, c42);
        fb.ret(&[sum]);
    }

    // 5. Helper function that clobbers caller-saved registers (`x0..x17`) to force DefPt
    //    spill/copy of outputs produced by single-successor `InlineAsmBr`.
    let f_clobber = mb.declare_function(
        "clobber_call",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(f_clobber);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let c100 = fb.const_int(TypeId::I64, 100);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, x, c100);
        fb.ret(&[sum]);
    }

    // 6. Single-successor `asm_goto_with_outputs` where `fallthrough == label_0`:
    //    `{0}` is pinned to caller-saved `x0` and live across a call in the sole successor,
    //    so `DefPt` edits MUST run on BOTH fallthrough (`x == 0`) AND branch-taken (`x != 0`) paths!
    let f_single_same = mb.declare_function(
        "asm_goto_single_succ_same_target",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(f_single_same);
        let entry = fb.create_block();
        let next = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let asm = AsmData {
            template: "add {0}, {1}, #11\ncbnz {1}, {2}".to_owned(),
            operands: vec![
                AsmOperandKind::Out {
                    constraint: "x0".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                nomem: true,
                nostack: true,
                ..AsmOptions::default()
            },
        };
        let out_v = fb
            .inline_asm_br(asm, TypeId::I64, Some(next), &[next])
            .1
            .expect("single output value");

        fb.switch_to_block(next);
        let call_res = fb
            .call(f_clobber, &[x], TypeId::I64, None, None)
            .expect("call result");
        let total = fb.binop(Opcode::Add, InstFlags::NONE, out_v, call_res);
        fb.ret(&[total]);
    }

    // 7. Single-successor `noreturn` `asm_goto_with_outputs` (`fallthrough = None`, 1 label):
    //    `b {2}` jumps to `local_exit`, executing `DefPt` edits before reaching `target`.
    let f_single_nr = mb.declare_function(
        "asm_goto_single_succ_noreturn_output",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(f_single_nr);
        let entry = fb.create_block();
        let target = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let asm = AsmData {
            template: "add {0}, {1}, #13\nb {2}".to_owned(),
            operands: vec![
                AsmOperandKind::Out {
                    constraint: "x0".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                nomem: true,
                nostack: true,
                noreturn: true,
                ..AsmOptions::default()
            },
        };
        let out_v = fb
            .inline_asm_br(asm, TypeId::I64, None, &[target])
            .1
            .expect("single output value");

        fb.switch_to_block(target);
        let call_res = fb
            .call(f_clobber, &[x], TypeId::I64, None, None)
            .expect("call result");
        let total = fb.binop(Opcode::Add, InstFlags::NONE, out_v, call_res);
        fb.ret(&[total]);
    }

    mb.finish()
}

#[test]
fn arm64_inline_asm_br_compiles_with_verified_regalloc_at_o0_and_o2() {
    for target_str in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let target = TargetSpec::parse(target_str).unwrap();
        let module = build_asm_goto_module(target);
        for opt in [OptLevel::None, OptLevel::Default] {
            let compiled = compile_checked(&module, opt);
            assert_eq!(compiled.functions.len(), 7);
            for cf in &compiled.functions {
                assert!(
                    !cf.bytes.is_empty() && cf.bytes.len() % 4 == 0,
                    "expected valid A64 instruction stream for {target_str} at {opt:?}"
                );
            }
            // Verify `asm_goto_cbnz` emitted a 64-bit `cbnz` (`0xb5`, or `cbz` `0xb4` after -O2 branch inversion).
            let cbnz_words: Vec<u32> = compiled.functions[0]
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            let has_cb_branch = if opt == OptLevel::None {
                cbnz_words.iter().any(|&w| (w >> 24) == 0xb5)
            } else {
                cbnz_words
                    .iter()
                    .any(|&w| matches!(w >> 24, 0xb4 | 0xb5))
            };
            assert!(
                has_cb_branch,
                "expected 64-bit `cbnz`/`cbz` instruction in asm_goto_cbnz at {opt:?}: {cbnz_words:#x?}"
            );
            // Verify `asm_goto_noreturn` emitted an unconditional `b` at -O0 (may fold fallthrough `b .+4` at -O2).
            if opt == OptLevel::None {
                let nr_words: Vec<u32> = compiled.functions[3]
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_le_bytes(c))
                    .collect();
                assert!(
                    nr_words.iter().any(|&w| (w >> 26) == 0b000101),
                    "expected unconditional `b` instruction in asm_goto_noreturn at -O0: {nr_words:#x?}"
                );
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn arm64_inline_asm_br_executes_natively_on_apple_silicon() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let module = build_asm_goto_module(target);
    verify_module(&module).expect("module verifies");
    let obj_bytes = common::object_bytes(&module).expect("object_bytes");

    let dir = common::scratch_dir("asm_goto_e2e");
    let obj_path = dir.join("asm_goto.o");
    std::fs::write(&obj_path, &obj_bytes).expect("write .o");

    let c_src = r#"
#include <stdint.h>
#include <stdio.h>

extern int64_t asm_goto_cbnz(int64_t x);
extern int64_t asm_goto_with_output(int64_t x);
extern int64_t asm_goto_multi_output(int64_t x);
extern int64_t asm_goto_noreturn(int64_t x);
extern int64_t asm_goto_single_succ_same_target(int64_t x);
extern int64_t asm_goto_single_succ_noreturn_output(int64_t x);

int main(void) {
    if (asm_goto_cbnz(0) != 10) return 1;
    if (asm_goto_cbnz(99) != 20) return 2;

    if (asm_goto_with_output(0) != 107) return 3;
    if (asm_goto_with_output(5) != 212) return 4;

    if (asm_goto_multi_output(0) != 8) return 5;
    if (asm_goto_multi_output(10) != 15) return 6;

    if (asm_goto_noreturn(7) != 49) return 7;
    if (asm_goto_single_succ_same_target(0) != 111) return 8;
    if (asm_goto_single_succ_same_target(5) != 121) return 9;
    if (asm_goto_single_succ_noreturn_output(9) != 131) return 10;
    printf("OK\n");
    return 0;
}
"#;
    let (code, stdout, stderr) = common::link_and_run(&dir, &[obj_path], c_src);
    assert_eq!(code, 0, "native execution failed: stdout={stdout} stderr={stderr}");
    assert_eq!(stdout.trim(), "OK");
}
