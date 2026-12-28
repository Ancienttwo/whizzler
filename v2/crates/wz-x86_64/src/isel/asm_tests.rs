//! Unit tests for `isel::asm` inline assembly lowering (discarded `TypeId::VOID`
//! output alignment and `clobber_abi` unwind / `efiapi` variants).

use wz_ir::{AsmData, AsmOperandKind, AsmOptions, ModuleBuilder, Signature, TypeId};
use wz_regalloc::{Constraint, Operand, PRegSet};
use wz_target::{CallingConv, TargetSpec, X86_64Features};

use crate::enc::regs::{Gpr, SymRef};
use crate::isel::{ModuleInfo, lower_function};
use crate::regs::{call_clobbers, call_clobbers_for_target, preg_gpr};
use crate::vcode::MKind;
use crate::{ModuleCtx, compile_module};

fn compile_single(m: &wz_ir::Module) -> crate::isel::LoweredFunc {
    let func_syms = vec![SymRef(0)];
    let mi = ModuleInfo::new(m, func_syms.clone(), Vec::new(), Vec::new(), 1).with_pic(true);
    let lowered = lower_function(&mi, &m.functions[0]).expect("lower_function");
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let _compiled = compile_module(m, &ctx).expect("compile_module must succeed");
    lowered
}

#[test]
fn discarded_void_out_does_not_shift_subsequent_output_vregs() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "asm_void_out_single",
        vec![],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let res = fb
            .inline_asm(
                AsmData {
                    template: "mov {0}, 1\nmov {1}, 42".into(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".into(),
                            ty: TypeId::VOID,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".into(),
                            ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .expect("single i64 inline_asm result");
        fb.ret(&[res]);
        fb.finish();
    }
    let m = mb.finish();
    let lowered = compile_single(&m);

    // Find the InlineAsm defs: op 0 is the discarded VOID scratch, op 1 is the real result VReg.
    let asm_inst = lowered
        .vcode
        .insts
        .iter()
        .find(|i| matches!(i.kind, MKind::InlineAsm(_)))
        .expect("missing InlineAsm");
    let asm_ops = &lowered.vcode.ops
        [asm_inst.ops_start as usize..(asm_inst.ops_start as usize + asm_inst.ops_len as usize)];
    let defs: Vec<_> = asm_ops
        .iter()
        .filter_map(|op| match *op {
            Operand::Def(v, _) | Operand::EarlyClobber(v, _) => Some(v),
            _ => None,
        })
        .collect();
    assert_eq!(defs.len(), 2, "expected 2 output defs: {defs:?}");
    assert_ne!(defs[0], defs[1], "VOID scratch must be distinct from real output");

    // The return value fixed-use in `rax` must bind to defs[1] (NOT defs[0]!).
    let ret_vreg = lowered
        .vcode
        .insts
        .iter()
        .filter(|i| matches!(i.kind, MKind::FixedUses))
        .flat_map(|i| {
            let s = i.ops_start as usize;
            &lowered.vcode.ops[s..s + i.ops_len as usize]
        })
        .find_map(|op| match *op {
            Operand::Use(v, Constraint::Fixed(p)) if p == preg_gpr(Gpr::Rax) => Some(v),
            _ => None,
        })
        .expect("missing return FixedUses in rax");
    assert_eq!(
        ret_vreg, defs[1],
        "real output must bind to op 1 (defs[1]), not shifted onto discarded op 0 (defs[0])"
    );
}

#[test]
fn discarded_void_inout_and_out_preserve_pair_outputs() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "asm_void_pair",
        vec![TypeId::I32],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let pair_ty = TypeId::pair(TypeId::I64, TypeId::I64).expect("pair(i64, i64)");
        let res = fb
            .inline_asm(
                AsmData {
                    template: "mov {0}, 0\nmov {1}, 10\nadd {2}, 1\nmov {3}, 20".into(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".into(),
                            ty: TypeId::VOID,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".into(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::InOut {
                            constraint: "reg".into(),
                            in_value: x,
                            out_ty: TypeId::VOID,
                        },
                        AsmOperandKind::LateOut {
                            constraint: "reg".into(),
                            ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                pair_ty,
            )
            .expect("pair inline_asm result");
        let a = fb.extract_result(res, 0);
        let b = fb.extract_result(res, 1);
        let sum = fb.add(a, b);
        fb.ret(&[sum]);
        fb.finish();
    }
    let m = mb.finish();
    let lowered = compile_single(&m);

    // InlineAsm should emit 4 defs: [scratch_0, real_0, scratch_inout, real_1].
    let asm_inst = lowered
        .vcode
        .insts
        .iter()
        .find(|i| matches!(i.kind, MKind::InlineAsm(_)))
        .expect("missing InlineAsm");
    let asm_ops = &lowered.vcode.ops
        [asm_inst.ops_start as usize..(asm_inst.ops_start as usize + asm_inst.ops_len as usize)];
    let defs: Vec<_> = asm_ops
        .iter()
        .filter_map(|op| match *op {
            Operand::Def(v, _) | Operand::EarlyClobber(v, _) => Some(v),
            _ => None,
        })
        .collect();
    assert_eq!(defs.len(), 4, "expected 4 defs across 2 VOID + 2 real outputs");

    // ExtractResult(0) and ExtractResult(1) lower to MKind::Copy using defs[1] and defs[3].
    let copied_srcs: Vec<_> = lowered
        .vcode
        .insts
        .iter()
        .filter(|i| matches!(i.kind, MKind::Copy))
        .filter_map(|i| {
            let s = i.ops_start as usize;
            lowered.vcode.ops[s..s + i.ops_len as usize]
                .iter()
                .find_map(|op| match *op {
                    Operand::Use(v, _) => Some(v),
                    _ => None,
                })
        })
        .collect();
    assert!(
        copied_srcs.contains(&defs[1]) && copied_srcs.contains(&defs[3]),
        "pair outputs must read defs[1] and defs[3], got copied_srcs={copied_srcs:?}, defs={defs:?}"
    );
    assert!(
        !copied_srcs.contains(&defs[0]) && !copied_srcs.contains(&defs[2]),
        "discarded VOID outputs defs[0]/defs[2] must not be consumed as results"
    );
}

#[test]
fn clobber_abi_accepts_unwind_and_efiapi_variants() {
    let feats = X86_64Features::baseline();
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let target = TargetSpec::parse(triple).unwrap();
        let cases: [(&str, PRegSet); 5] = [
            (
                "C-unwind",
                call_clobbers_for_target(&target, CallingConv::C, feats),
            ),
            (
                "system-unwind",
                call_clobbers_for_target(&target, CallingConv::C, feats),
            ),
            ("sysv64-unwind", call_clobbers(CallingConv::SysV64, feats)),
            ("win64-unwind", call_clobbers(CallingConv::Win64, feats)),
            ("efiapi", call_clobbers(CallingConv::Win64, feats)),
        ];
        for (clob, expected) in cases {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function_sig(
                format!("clob_{clob}"),
                Signature::new(vec![], vec![], CallingConv::C),
            );
            {
                let mut fb = mb.build_function(fid);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let _ = fb.inline_asm(
                    AsmData {
                        template: "nop".into(),
                        operands: vec![],
                        clobbers: vec![clob.to_owned()],
                        options: AsmOptions {
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::VOID,
                );
                fb.ret(&[]);
                fb.finish();
            }
            let m = mb.finish();
            let lowered = compile_single(&m);
            let got = lowered
                .vcode
                .insts
                .iter()
                .filter(|i| matches!(i.kind, MKind::InlineAsm(_)))
                .flat_map(|i| {
                    let s = i.ops_start as usize;
                    &lowered.vcode.ops[s..s + i.ops_len as usize]
                })
                .find_map(|op| match *op {
                    Operand::CallClobberSet(set) => Some(set),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{triple}: missing CallClobberSet for `{clob}`"));
            assert_eq!(
                got, expected,
                "{triple}: clobber_abi(`{clob}`) mismatch"
            );
        }
    }
}
