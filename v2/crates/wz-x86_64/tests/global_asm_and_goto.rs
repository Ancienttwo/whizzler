//! Pure-Rust x86-64 `global_asm!` tests (Intel & AT&T syntax, local numeric labels,
//! PIC/RIP-relative symbols, GAS macros, DWARF `.cfi_*`, Windows `.seh_*`, `wz-obj`
//! roundtrips, and differential byte verification against `llvm-mc`).

use std::io::Write;
use std::process::{Command, Stdio};

use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, CallingConv, DataSection, Module, ModuleBuilder,
    Signature, TypeId, verify_module,
};
use wz_regalloc::{EditPhase, InstPoint, MachineFunc as _};
use wz_obj::{
    DataObject as ObjDataObject, DefinedFunction as ObjDefinedFunction, Linkage as ObjLinkage,
    ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, SymbolDecl, SymbolKind, UnwindRecord,
    Win64UnwindCode, write_object,
};
use wz_target::TargetSpec;
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

#[test]
fn assembles_x86_64_intel_and_att_global_asm_with_labels_and_macros() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64);
    let ext_id = m.declare_extern_func("count_down", sig);

    m.global_asm.push(
        r#"
.equ STEP, 1
.macro dec_step reg
    sub \reg, STEP
.endm

.text
.globl count_down
.type count_down, @function
.align 16
count_down:
    .cfi_startproc
    push rbp
    .cfi_def_cfa_offset 16
    .cfi_offset rbp, -16
    mov rbp, rsp
    .cfi_def_cfa_register rbp
    xor eax, eax
1:
    test rdi, rdi
    jz 2f
    add rax, rdi
    dec_step rdi
    jmp 1b
2:
    pop rbp
    .cfi_def_cfa rsp, 8
    ret
    .cfi_endproc
.size count_down, . - count_down

.att_syntax
.globl att_add
att_add:
    .cfi_startproc
    leaq (%rdi,%rsi,1), %rax
    retq
    .cfi_endproc
"#
        .to_owned(),
    );

    let func_syms = [SymRef(0)];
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
    let compiled = compile_module(&m, &ctx).expect("x86-64 global_asm must compile cleanly");
    assert_eq!(compiled.global_asm_functions.len(), 2);

    let cd = &compiled.global_asm_functions[0];
    assert_eq!(cd.name, "count_down");
    assert_eq!(cd.sym, func_syms[ext_id.index()]);
    assert_eq!(cd.linkage, ObjLinkage::Global);
    assert_eq!(cd.align, 16);
    assert!(matches!(cd.unwind, Some(UnwindRecord::DwarfCfi { .. })));

    let att = &compiled.global_asm_functions[1];
    assert_eq!(att.name, "att_add");
    assert_eq!(att.bytes, vec![0x48, 0x8D, 0x04, 0x37, 0xC3]);

    // Roundtrip through `wz-obj` ELF64 and verify `.eh_frame` is emitted!
    let mut obj = ObjectModule::new(target);
    for gf in compiled.global_asm_functions {
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(gf.sym.0),
                name: gf.name,
                linkage: gf.linkage,
                visibility: gf.visibility,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: true,
            },
            bytes: gf.bytes,
            align: gf.align,
            relocs: gf.relocs,
            unwind: gf.unwind,
            cold: false,
            address_significant: true,
            comdat: gf.comdat,
            section_override: gf.section_override,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }
    let elf_bytes = write_object(&target, &obj, &ObjectOptions::default())
        .expect("ELF64 wz-obj emission must succeed");
    let parsed = object::File::parse(&*elf_bytes).unwrap();
    assert!(parsed.sections().any(|s| s.name() == Ok(".eh_frame")));
    assert!(parsed.symbols().any(|s| s.name() == Ok("count_down")));
    assert!(parsed.symbols().any(|s| s.name() == Ok("att_add")));
}

#[test]
fn assembles_x86_64_pic_rip_relative_and_got_relocs() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let data_id = m.add_data_object("my_global", 8, DataSection::Data, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    m.global_asm.push(
        r#"
.text
.globl load_globals
load_globals:
    lea rax, [rip + my_global]
    mov rcx, qword ptr [rip + ext_got_sym@GOTPCREL]
    call ext_callee@PLT
    ret
"#
        .to_owned(),
    );

    let data_syms = [SymRef(10)];
    let ctx = ModuleCtx {
        func_syms: &[],
        data_syms: &data_syms,
        extern_data: &[false],
        first_free_sym: 11,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(&m, &ctx).expect("PIC global_asm must compile cleanly");
    assert_eq!(compiled.global_asm_functions.len(), 1);
    let f = &compiled.global_asm_functions[0];
    assert_eq!(f.relocs.len(), 3);
    assert_eq!(f.relocs[0].symbol, ObjSymbolId(data_syms[data_id.index()].0));
    assert_eq!(f.relocs[0].kind, RelocKind::PcRel32);
    assert!(matches!(
        f.relocs[1].kind,
        RelocKind::GotPcRel32 | RelocKind::GotLoadPcRel32 | RelocKind::GotPcRelX32
    ));
    assert_eq!(f.relocs[2].kind, RelocKind::CallRel32);
    assert_eq!(compiled.global_asm_externs.len(), 2);
}

#[test]
fn assembles_x86_64_win64_seh_unwind_and_roundtrips_coff() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut m = Module::new(target);
    m.global_asm.push(
        r#"
.text
.globl win_save_ctx
.seh_proc win_save_ctx
win_save_ctx:
    push rbp
    .seh_pushreg rbp
    mov rbp, rsp
    .seh_setframe rbp, 0
    sub rsp, 48
    .seh_stackalloc 48
    movaps [rsp + 16], xmm6
    .seh_savexmm xmm6, 16
    .seh_endprologue
    mov rax, rcx
    add rsp, 48
    pop rbp
    ret
.seh_endproc

.section .rdata,"dr"
win_const:
    .quad 0x1122334455667788
"#
        .to_owned(),
    );

    let ctx = ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 0,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(&m, &ctx).expect("Win64 SEH global_asm must compile cleanly");
    assert_eq!(compiled.global_asm_functions.len(), 1);
    let f = &compiled.global_asm_functions[0];
    match &f.unwind {
        Some(UnwindRecord::Win64Unwind {
            prolog_size,
            frame_reg,
            frame_offset,
            codes,
            ..
        }) => {
            assert!(*prolog_size > 0);
            assert_eq!(*frame_reg, 5);
            assert_eq!(*frame_offset, 0);
            assert!(codes.iter().any(|c| matches!(c, Win64UnwindCode::PushNonVol { reg: 5, .. })));
            assert!(codes.iter().any(|c| matches!(c, Win64UnwindCode::SetFpReg { .. })));
            assert!(codes.iter().any(|c| matches!(c, Win64UnwindCode::AllocSmall { size: 48, .. })));
            assert!(codes.iter().any(|c| matches!(c, Win64UnwindCode::SaveXmm128 { reg: 6, stack_offset: 16, .. })));
        }
        other => panic!("expected Win64Unwind, got {other:?}"),
    }

    let mut obj = ObjectModule::new(target);
    for gf in compiled.global_asm_functions {
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(gf.sym.0),
                name: gf.name,
                linkage: gf.linkage,
                visibility: gf.visibility,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: true,
            },
            bytes: gf.bytes,
            align: gf.align,
            relocs: gf.relocs,
            unwind: gf.unwind,
            cold: false,
            address_significant: true,
            comdat: gf.comdat,
            section_override: gf.section_override,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }
    for gd in compiled.global_asm_data {
        obj.data.push(ObjDataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(gd.sym.0),
                name: gd.name,
                linkage: gd.linkage,
                visibility: gd.visibility,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: true,
            },
            section: gd.section,
            bytes: gd.bytes,
            zero_fill_len: gd.zero_fill_len,
            align: gd.align,
            relocs: gd.relocs,
            address_significant: true,
            comdat: gd.comdat,
            section_override: gd.section_override,
        });
    }
    let coff_bytes = write_object(&target, &obj, &ObjectOptions::default())
        .expect("PE/COFF wz-obj emission must succeed");
    let parsed = object::File::parse(&*coff_bytes).unwrap();
    assert!(parsed.sections().any(|s| s.name() == Ok(".pdata")));
    assert!(parsed.sections().any(|s| s.name() == Ok(".xdata")));
    assert!(parsed.symbols().any(|s| s.name() == Ok("win_save_ctx")));
}

/// Runs `/opt/homebrew/opt/llvm/bin/llvm-mc -triple=x86_64-unknown-linux-gnu --show-encoding`
/// and extracts the assembled instruction byte stream.
fn llvm_mc_assemble(asm: &str) -> Option<Vec<u8>> {
    let mc_path = "/opt/homebrew/opt/llvm/bin/llvm-mc";
    if !std::path::Path::new(mc_path).exists() {
        return None;
    }
    let mut child = Command::new(mc_path)
        .args(["-triple=x86_64-unknown-linux-gnu", "--show-encoding"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.as_mut()?.write_all(asm.as_bytes()).ok()?;
    let output = child.wait_with_output().ok()?;
    assert!(
        output.status.success(),
        "llvm-mc failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).ok()?;
    let mut bytes = Vec::new();
    for line in stdout.lines() {
        if let Some(pos) = line.find("encoding: [") {
            let rest = &line[pos + "encoding: [".len()..];
            if let Some(end) = rest.find(']') {
                for tok in rest[..end].split(',') {
                    let t = tok.trim();
                    if let Some(hex) = t.strip_prefix("0x") {
                        bytes.push(u8::from_str_radix(hex, 16).unwrap());
                    }
                }
            }
        }
    }
    Some(bytes)
}

#[test]
fn differential_verify_x86_64_global_asm_bytes_against_llvm_mc() {
    let intel_snippet = r#"
.intel_syntax noprefix
.text
.globl diff_fn
diff_fn:
    push rbp
    mov rbp, rsp
    sub rsp, 32
    mov rax, rdi
    add rax, rsi
    imul rax, rdx, 13
    mov [rbp - 8], rax
    mov rcx, [rbp - 8]
    xor eax, eax
    cmp rcx, 0
    cmovg rax, rcx
    shl rax, 2
    bswap rax
    add rsp, 32
    pop rbp
    ret
"#;

    let Some(expected_bytes) = llvm_mc_assemble(intel_snippet) else {
        return;
    };
    assert!(!expected_bytes.is_empty());

    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    m.global_asm.push(intel_snippet.to_owned());
    let ctx = ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 0,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(&m, &ctx).expect("diff_fn must assemble cleanly");
    assert_eq!(
        compiled.global_asm_functions[0].bytes, expected_bytes,
        "x86-64 global_asm bytes must match llvm-mc bit-for-bit!"
    );

    // Also differentially verify AT&T syntax snippet.
    let att_snippet = r#"
.att_syntax
.text
.globl diff_att
diff_att:
    pushq %rbx
    movq %rdi, %rbx
    addq %rsi, %rbx
    movq %rbx, %rax
    popq %rbx
    retq
"#;
    let expected_att = llvm_mc_assemble(att_snippet).unwrap();
    let mut m2 = Module::new(target);
    m2.global_asm.push(att_snippet.to_owned());
    let compiled2 = compile_module(&m2, &ctx).expect("diff_att must assemble cleanly");
    assert_eq!(
        compiled2.global_asm_functions[0].bytes, expected_att,
        "AT&T global_asm bytes must match llvm-mc bit-for-bit!"
    );
}

fn compile_and_verify_single_fn(
    m: &Module,
    func_syms: &[SymRef],
    first_free_sym: u32,
) -> wz_x86_64::CompiledModule {
    verify_module(m).expect("WZIR module must verify cleanly");
    let ctx = ModuleCtx {
        func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(m, &ctx).expect("wz-x86_64 compile_module must succeed")
}

#[test]
fn e2e_inline_asm_br_fallthrough_and_label_target_verifies_displacement() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "asm_br_branch",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let lbl_const_inst;
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let x = fb.param(0);
        let bb_ft = fb.create_block();
        let bb_lbl = fb.create_block();

        fb.switch_to_block(entry);
        let asm_data = AsmData {
            template: "test {0}, {0}; jnz {1}".to_owned(),
            operands: vec![
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: Vec::new(),
            options: AsmOptions::default(),
        };
        let (_, res) = fb.inline_asm_br(asm_data, TypeId::VOID, Some(bb_ft), &[bb_lbl]);
        assert!(res.is_none());

        fb.switch_to_block(bb_ft);
        let c11 = fb.const_int(TypeId::I64, 11);
        fb.ret(&[c11]);

        fb.switch_to_block(bb_lbl);
        let c42 = fb.const_int(TypeId::I64, 42);
        lbl_const_inst = fb.func().blocks[bb_lbl.index()].first_inst.raw();
        fb.ret(&[c42]);
    }
    let m = mb.finish();
    let compiled = compile_and_verify_single_fn(&m, &[SymRef(0)], 1);
    assert_eq!(compiled.functions.len(), 1);
    assert!(!compiled.functions[0].bytes.is_empty());

    // Also run ISel + regalloc::verify + emit (with debug inst_offsets) to verify exact `jnz` displacement!
    let mi = wz_x86_64::isel::ModuleInfo::new(&m, vec![SymRef(0)], Vec::new(), Vec::new(), 1);
    let func = m.defined_func(fid).unwrap();
    let lowered = wz_x86_64::isel::lower_function(&mi, func)
        .expect("ISel for InlineAsmBr must succeed");
    let env = wz_x86_64::regs::sysv64_env(lowered.features, lowered.force_fp);
    let alloc = wz_regalloc::allocate(&lowered.vcode, &env).expect("regalloc must succeed");
    wz_regalloc::verify(&lowered.vcode, &env, &alloc).expect("regalloc verify must succeed");

    let frame = wz_x86_64::frame::FrameLayout::compute(
        lowered.abi,
        &func.slots,
        &alloc.spill_slots,
        alloc.clobbered_callee_saved,
        lowered.has_calls,
        lowered.max_out_stack,
        lowered.force_fp,
        false,
    );
    let emit_cfg = wz_x86_64::emit::EmitConfig {
        format: target.object_format(),
        pic: true,
        features: lowered.features,
        patchable_min_prefix: 0,
        chkstk_sym: None,
        returns_wide_avx: lowered.returns_wide_avx,
        emit_debug: true,
        opt_size: false,
        external_const_pool: false,
    };
    let emitted = wz_x86_64::emit::emit_function(&lowered.vcode, &alloc, &frame, &emit_cfg)
        .expect("emit must succeed");

    let term = lowered.vcode.block_insts(wz_regalloc::Block(0)).last();
    match &lowered.vcode.insts[term.index()].kind {
        wz_x86_64::vcode::MKind::InlineAsmBr(data) => {
            assert_eq!(data.label_targets.len(), 1);
            assert!(data.fallthrough.is_some());
        }
        other => panic!("expected MKind::InlineAsmBr terminator, got {other:?}"),
    }
    let lbl_off = emitted
        .inst_offsets
        .iter()
        .find_map(|&(ir_raw, off)| (ir_raw == lbl_const_inst).then_some(off as isize))
        .expect("expected debug offset for label block's first instruction");

    // Verify a `jnz rel8` (0x75) or `jnz rel32` (0x0F 0x85) resolves exactly to `lbl_off`.
    let bytes = &emitted.bytes;
    let mut found_valid_jnz = false;
    for i in 0..lbl_off as usize {
        if bytes[i] == 0x75 && i + 2 <= bytes.len() {
            let disp = bytes[i + 1] as i8 as isize;
            if (i as isize + 2 + disp) == lbl_off {
                found_valid_jnz = true;
                break;
            }
        }
        if bytes[i] == 0x0F && i + 6 <= bytes.len() && bytes[i + 1] == 0x85 {
            let disp = i32::from_le_bytes(bytes[i + 2..i + 6].try_into().unwrap()) as isize;
            if (i as isize + 6 + disp) == lbl_off {
                found_valid_jnz = true;
                break;
            }
        }
    }
    assert!(
        found_valid_jnz,
        "expected jnz targeting label block offset {lbl_off} in bytes {bytes:02x?}"
    );
}

#[test]
fn e2e_inline_asm_br_goto_with_outputs_edge_in_and_multi_output_token() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();

    // Part A: single output defined by `InlineAsmBr`, used in BOTH fallthrough and label blocks
    // across clobbering calls so `wz-regalloc` materializes `EdgeIn` edits on both successors.
    let mut mb = ModuleBuilder::new(target);
    let ext_sig = Signature::new(vec![], vec![], CallingConv::SysV64);
    let clobber_fn = mb.declare_extern("clobber_all", ext_sig);
    let fid = mb.declare_function(
        "asm_goto_single_out",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let x = fb.param(0);
        let bb_ft = fb.create_block();
        let bb_lbl = fb.create_block();

        fb.switch_to_block(entry);
        let asm_data = AsmData {
            template: "mov {1}, {0}; add {1}, 7; test {0}, {0}; jnz {2}".to_owned(),
            operands: vec![
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Out {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: Vec::new(),
            options: AsmOptions::default(),
        };
        let (_, out_opt) = fb.inline_asm_br(asm_data, TypeId::I64, Some(bb_ft), &[bb_lbl]);
        let out_val = out_opt.expect("InlineAsmBr output value");

        fb.switch_to_block(bb_ft);
        let _ = fb.call(clobber_fn, &[], TypeId::VOID, None, None);
        let one = fb.const_int(TypeId::I64, 1);
        let sum_ft = fb.add(out_val, one);
        fb.ret(&[sum_ft]);

        fb.switch_to_block(bb_lbl);
        let _ = fb.call(clobber_fn, &[], TypeId::VOID, None, None);
        let two = fb.const_int(TypeId::I64, 2);
        let sum_lbl = fb.add(out_val, two);
        fb.ret(&[sum_lbl]);
    }
    let m = mb.finish();
    let compiled = compile_and_verify_single_fn(&m, &[SymRef(0), SymRef(1)], 2);
    assert_eq!(compiled.functions.len(), 1);
    assert!(!compiled.functions[0].bytes.is_empty());

    // Explicitly verify `EdgeIn` materialization with zero `DefPt(term)` edits.
    let mi = wz_x86_64::isel::ModuleInfo::new(
        &m,
        vec![SymRef(0), SymRef(1)],
        Vec::new(),
        Vec::new(),
        2,
    );
    let func = m.defined_func(fid).unwrap();
    let lowered = wz_x86_64::isel::lower_function(&mi, func)
        .expect("ISel for asm_goto_with_outputs must succeed");
    let env = wz_x86_64::regs::sysv64_env(lowered.features, lowered.force_fp);
    let alloc = wz_regalloc::allocate(&lowered.vcode, &env).expect("regalloc must succeed");
    wz_regalloc::verify(&lowered.vcode, &env, &alloc).expect("regalloc verify must succeed");

    let term = lowered.vcode.block_insts(wz_regalloc::Block(0)).last();
    assert!(
        alloc.edits_at(InstPoint::def_pt(term)).is_empty(),
        "multi-successor InlineAsmBr must never have DefPt edits"
    );
    // Confirm the output value is live into both successors and regalloc placed it in either a
    // callee-saved reg or spilled it cleanly via `EdgeIn` edits (never `DefPt`).
    for &succ in lowered.vcode.succs(wz_regalloc::Block(0)) {
        let head = InstPoint::use_pt(lowered.vcode.block_insts(succ).start);
        for edit in alloc.edits_at(head) {
            assert!(
                matches!(
                    edit.phase(),
                    EditPhase::EdgeIn | EditPhase::Transition | EditPhase::OperandCopy
                ),
                "unexpected edit phase at head of successor {succ:?}: {:?}",
                edit.phase()
            );
        }
    }

    // Part B: multi-output `TypeId::TOKEN` + `ExtractResult` used in BOTH fallthrough and label blocks,
    // with `clobber_abi("sysv64")` + calls forcing `EdgeIn` spills on fixed/caller-saved outputs!
    let mut mb2 = ModuleBuilder::new(target);
    let ext_sig2 = Signature::new(vec![], vec![], CallingConv::SysV64);
    let clobber_fn2 = mb2.declare_extern("clobber_all", ext_sig2);
    let fid2 = mb2.declare_function(
        "asm_goto_token_multi_out",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb2.build_function(fid2);
        let entry = fb.create_block();
        let x = fb.param(0);
        let bb_ft = fb.create_block();
        let bb_lbl = fb.create_block();

        fb.switch_to_block(entry);
        let asm_data = AsmData {
            template: "mov rax, {0}; mov rcx, {0}; add rcx, 10; test {0}, {0}; jnz {3}".to_owned(),
            operands: vec![
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Out {
                    constraint: "rax".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::LateOut {
                    constraint: "rcx".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: Vec::new(),
            options: AsmOptions::default(),
        };
        let (_, tok_opt) = fb.inline_asm_br(asm_data, TypeId::TOKEN, Some(bb_ft), &[bb_lbl]);
        let tok = tok_opt.expect("InlineAsmBr TOKEN value");

        fb.switch_to_block(bb_ft);
        let _ = fb.call(clobber_fn2, &[], TypeId::VOID, None, None);
        let a_ft = fb.extract_result(tok, 0);
        let b_ft = fb.extract_result(tok, 1);
        let sum = fb.add(a_ft, b_ft);
        fb.ret(&[sum]);

        fb.switch_to_block(bb_lbl);
        let _ = fb.call(clobber_fn2, &[], TypeId::VOID, None, None);
        let a_lbl = fb.extract_result(tok, 0);
        let b_lbl = fb.extract_result(tok, 1);
        let diff = fb.sub(b_lbl, a_lbl);
        fb.ret(&[diff]);
    }
    let m2 = mb2.finish();
    let compiled2 = compile_and_verify_single_fn(&m2, &[SymRef(0), SymRef(1)], 2);
    assert_eq!(compiled2.functions.len(), 1);
    assert!(!compiled2.functions[0].bytes.is_empty());

    // Fixed caller-saved `rax`/`rcx` outputs live across calls in BOTH successors MUST emit `EdgeIn`!
    let mi2 = wz_x86_64::isel::ModuleInfo::new(
        &m2,
        vec![SymRef(0), SymRef(1)],
        Vec::new(),
        Vec::new(),
        2,
    );
    let func2 = m2.defined_func(fid2).unwrap();
    let lowered2 = wz_x86_64::isel::lower_function(&mi2, func2)
        .expect("ISel for multi-output TOKEN InlineAsmBr must succeed");
    let env2 = wz_x86_64::regs::sysv64_env(lowered2.features, lowered2.force_fp);
    let alloc2 = wz_regalloc::allocate(&lowered2.vcode, &env2).expect("regalloc2 must succeed");
    wz_regalloc::verify(&lowered2.vcode, &env2, &alloc2).expect("regalloc2 verify must succeed");
    for &succ in lowered2.vcode.succs(wz_regalloc::Block(0)) {
        let head = InstPoint::use_pt(lowered2.vcode.block_insts(succ).start);
        assert!(
            alloc2.edits_at(head).iter().any(|e| e.phase() == EditPhase::EdgeIn),
            "expected EdgeIn edit on successor {succ:?} for caller-saved fixed InlineAsmBr outputs"
        );
    }
}

#[test]
fn e2e_inline_asm_br_noreturn_unconditional_label_jump() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // 1. Single-label `noreturn` with 0 register operands (`ops[0] == BlockId::INVALID`).
    let f0 = mb.declare_function(
        "asm_br_noreturn_zero_ops",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(f0);
        let entry = fb.create_block();
        let target_bb = fb.create_block();

        fb.switch_to_block(entry);
        let asm_data = AsmData {
            template: "jmp {0}".to_owned(),
            operands: vec![AsmOperandKind::Label(0)],
            clobbers: Vec::new(),
            options: AsmOptions {
                noreturn: true,
                ..AsmOptions::default()
            },
        };
        let _ = fb.inline_asm_br(asm_data, TypeId::VOID, None, &[target_bb]);

        fb.switch_to_block(target_bb);
        let c99 = fb.const_int(TypeId::I64, 99);
        fb.ret(&[c99]);
    }

    // 2. Single-label `noreturn` WITH a register input (tests single-succ local_exit trampoline).
    let f1 = mb.declare_function(
        "asm_br_noreturn_with_input",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(f1);
        let entry = fb.create_block();
        let x = fb.param(0);
        let target_bb = fb.create_block();

        fb.switch_to_block(entry);
        let asm_data = AsmData {
            template: "test {0}, {0}; jmp {1}".to_owned(),
            operands: vec![
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                noreturn: true,
                ..AsmOptions::default()
            },
        };
        let _ = fb.inline_asm_br(asm_data, TypeId::VOID, None, &[target_bb]);

        fb.switch_to_block(target_bb);
        let c5 = fb.const_int(TypeId::I64, 5);
        let out = fb.add(x, c5);
        fb.ret(&[out]);
    }

    // 3. Multi-label `noreturn` (`ops[0] == BlockId::INVALID`, branches to label 0 or label 1).
    let f2 = mb.declare_function(
        "asm_br_noreturn_two_labels",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(f2);
        let entry = fb.create_block();
        let x = fb.param(0);
        let bb_a = fb.create_block();
        let bb_b = fb.create_block();

        fb.switch_to_block(entry);
        let asm_data = AsmData {
            template: "test {0}, {0}; jnz {1}; jmp {2}".to_owned(),
            operands: vec![
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Label(0),
                AsmOperandKind::Label(1),
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                noreturn: true,
                ..AsmOptions::default()
            },
        };
        let _ = fb.inline_asm_br(asm_data, TypeId::VOID, None, &[bb_a, bb_b]);

        fb.switch_to_block(bb_a);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.ret(&[c1]);

        fb.switch_to_block(bb_b);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.ret(&[c2]);
    }

    let m = mb.finish();
    let compiled = compile_and_verify_single_fn(&m, &[SymRef(0), SymRef(1), SymRef(2)], 3);
    assert_eq!(compiled.functions.len(), 3);
    for (idx, cf) in compiled.functions.iter().enumerate() {
        assert!(!cf.bytes.is_empty());
        let has_ud2 = cf.bytes.windows(2).any(|w| w == [0x0F, 0x0B]);
        if idx == 1 {
            assert!(
                !has_ud2,
                "single-successor local_exit InlineAsmBr {:?} must not emit dead trailing ud2",
                cf.func
            );
        } else {
            assert!(
                has_ud2,
                "noreturn InlineAsmBr function {:?} should emit trailing ud2",
                cf.func
            );
        }
    }
}

#[test]
fn global_asm_absolute_segment_offset_encodes_64bit_load_and_fails_closed_otherwise() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let ctx = ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 0,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    for (snippet, expected_bytes) in [
        (
            ".intel_syntax noprefix\n.text\n.globl f\nf:\n    mov rax, fs:[0x28]\n    ret\n",
            &[0x64, 0x48, 0x8B, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00, 0xC3][..],
        ),
        (
            ".intel_syntax noprefix\n.text\n.globl f\nf:\n    mov rax, gs:[0x58]\n    ret\n",
            &[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, 0xC3][..],
        ),
        (
            ".att_syntax\n.text\n.globl f\nf:\n    movq %fs:0x28, %rax\n    retq\n",
            &[0x64, 0x48, 0x8B, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00, 0xC3][..],
        ),
    ] {
        let mut m = Module::new(target);
        m.global_asm.push(snippet.to_owned());
        let compiled = compile_module(&m, &ctx)
            .unwrap_or_else(|e| panic!("64-bit segment-offset load should encode cleanly: {e}"));
        assert_eq!(compiled.global_asm_functions[0].bytes, expected_bytes);
    }

    for unsupported in [
        ".intel_syntax noprefix\n.text\n.globl f\nf:\n    mov eax, dword ptr fs:[0x28]\n    ret\n",
        ".intel_syntax noprefix\n.text\n.globl f\nf:\n    add rax, fs:[0x28]\n    ret\n",
    ] {
        let mut m = Module::new(target);
        m.global_asm.push(unsupported.to_owned());
        let err = compile_module(&m, &ctx)
            .expect_err("unsupported segment-offset form must fail closed, never encode [rbp + disp]");
        assert!(!err.to_string().is_empty());
    }
}
