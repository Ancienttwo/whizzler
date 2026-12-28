//! Integration tests for clean-room x86-64 module-level `global_asm!` assembly,
//! ELF/COFF/Mach-O object emission, Intel & AT&T syntax switching, fail-closed errors,
//! and native Win64 execution.

use object::{Object, ObjectSection, ObjectSymbol};
use rustc_hash::FxHashSet;
use wz_ir::{CallingConv, DataSection, Linkage, Module, ModuleBuilder, Signature};
use wz_obj::{
    DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions,
    RelocKind, SectionKind, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
};
use wz_target::{ObjectFormat, TargetSpec};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

fn map_ir_linkage(l: Linkage) -> ObjLinkage {
    match l {
        Linkage::Internal | Linkage::Private | Linkage::AvailableExternally => ObjLinkage::Local,
        Linkage::External => ObjLinkage::Global,
        Linkage::WeakAny | Linkage::WeakOdr | Linkage::LinkOnceAny | Linkage::LinkOnceOdr => {
            ObjLinkage::Weak
        }
        Linkage::Common => ObjLinkage::Common,
    }
}

fn compile_and_emit_object(module: &Module) -> (CompiledModule, Vec<u8>) {
    let mut next_sym: u32 = 1;
    let mut func_syms = Vec::with_capacity(module.func_index.len());
    for _ in 0..module.func_index.len() {
        func_syms.push(SymRef(next_sym));
        next_sym += 1;
    }
    let mut data_syms = Vec::with_capacity(module.data_objects.len());
    let mut extern_data = Vec::with_capacity(module.data_objects.len());
    for _ in 0..module.data_objects.len() {
        data_syms.push(SymRef(next_sym));
        extern_data.push(false);
        next_sym += 1;
    }

    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &extern_data,
        first_free_sym: next_sym,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(module, &ctx)
        .unwrap_or_else(|e| panic!("compile_module failed for {}: {e}", module.target));

    let promoted_fn_syms: FxHashSet<u32> = compiled
        .global_asm_functions
        .iter()
        .map(|gf| gf.sym.0)
        .collect();
    let weak_ext_set: FxHashSet<u32> = compiled
        .global_asm_weak_externs
        .iter()
        .map(|s| s.0)
        .collect();

    let mut obj_funcs = Vec::with_capacity(
        compiled.functions.len() + compiled.funclets.len() + compiled.global_asm_functions.len(),
    );
    for cf in &compiled.functions {
        let ir_f = module.defined_func(cf.func).expect("defined IR function");
        obj_funcs.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(func_syms[cf.func.index()].0),
                name: ir_f.name.clone(),
                linkage: map_ir_linkage(ir_f.meta.linkage),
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
    for gf in &compiled.global_asm_functions {
        obj_funcs.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(gf.sym.0),
                name: gf.name.clone(),
                linkage: gf.linkage,
                visibility: gf.visibility,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: true,
            },
            bytes: gf.bytes.clone(),
            align: gf.align,
            relocs: gf.relocs.clone(),
            unwind: None,
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: gf.section_override.clone(),
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }

    let mut obj_data = Vec::new();
    let mut retained_symbols = Vec::new();
    for (idx, d) in module.data_objects.iter().enumerate() {
        let section = match d.section {
            DataSection::Rodata => SectionKind::Rodata,
            DataSection::Data => SectionKind::Data,
            DataSection::Bss => SectionKind::Bss,
            DataSection::Tls => SectionKind::TlsData,
            DataSection::InitArray => SectionKind::InitArray,
            DataSection::PgoCnt => SectionKind::Custom(".wz_pgo_cnt".to_owned()),
            DataSection::PgoMeta => SectionKind::Custom(".wz_pgo_meta".to_owned()),
        };
        obj_data.push(DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(data_syms[idx].0),
                name: d.name.clone(),
                linkage: map_ir_linkage(d.linkage),
                visibility: ObjVisibility::Default,
                kind: if d.section == DataSection::Tls {
                    SymbolKind::Tls
                } else {
                    SymbolKind::Data
                },
                weak_import: false,
                verbatim_name: false,
            },
            section,
            bytes: d.bytes.clone(),
            zero_fill_len: 0,
            align: d.align.max(1),
            relocs: Vec::new(),
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }
    obj_data.extend(compiled.const_pools.iter().cloned());
    for gd in &compiled.global_asm_data {
        let sym_id = ObjSymbolId(gd.sym.0);
        if gd.retained {
            retained_symbols.push(sym_id);
        }
        let kind = if matches!(gd.section, SectionKind::TlsData | SectionKind::TlsBss) {
            SymbolKind::Tls
        } else {
            SymbolKind::Data
        };
        obj_data.push(DataObject {
            symbol: SymbolDecl {
                id: sym_id,
                name: gd.name.clone(),
                linkage: gd.linkage,
                visibility: gd.visibility,
                kind,
                weak_import: false,
                verbatim_name: true,
            },
            section: gd.section.clone(),
            bytes: gd.bytes.clone(),
            zero_fill_len: gd.zero_fill_len,
            align: gd.align,
            relocs: gd.relocs.clone(),
            address_significant: !gd.bytes.is_empty() || gd.zero_fill_len > 0,
            comdat: None,
            section_override: gd.section_override.clone(),
        });
    }

    let mut extern_symbols = Vec::new();
    for ext in &module.extern_funcs {
        let sym = func_syms[ext.id.index()];
        if promoted_fn_syms.contains(&sym.0) {
            continue;
        }
        extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(sym.0),
            name: ext.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: weak_ext_set.contains(&sym.0),
            verbatim_name: false,
        });
    }
    for h in &compiled.helper_externs {
        extern_symbols.push(SymbolDecl {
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
    for ge in &compiled.global_asm_externs {
        extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(ge.sym.0),
            name: ge.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: ge.weak_import,
            verbatim_name: true,
        });
    }

    let obj_mod = ObjectModule {
        target: module.target,
        options: ObjectOptions::default(),
        functions: obj_funcs,
        function_aliases: Vec::new(),
        data: obj_data,
        data_aliases: Vec::new(),
        extern_symbols,
        debug_info: None,
        personality: None,
        retained_symbols,
        dllexport_symbols: Vec::new(),
        embedded_wzir: None,
    };
    let obj_bytes = wz_obj::write_object(&module.target, &obj_mod, &obj_mod.options)
        .unwrap_or_else(|e| panic!("wz_obj::write_object failed for {}: {e}", module.target));
    (compiled, obj_bytes)
}

fn compile_global_asm_only(triple: &str, asm: &str) -> Result<CompiledModule, String> {
    let target = TargetSpec::parse(triple).unwrap();
    let mut mb = ModuleBuilder::new(target);
    mb.add_global_asm(asm);
    let module = mb.finish();
    let ctx = ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(&module, &ctx).map_err(|e| e.to_string())
}

#[test]
fn intel_syntax_loop_rip_call_and_sse_across_elf_coff_macho() {
    for (triple, fn_sym, ext_sym, ro_sym, expected_call_reloc) in [
        (
            "x86_64-unknown-linux-gnu",
            "wz_intel_demo",
            "ext_sink",
            "ro_table",
            RelocKind::CallRel32,
        ),
        (
            "x86_64-pc-windows-msvc",
            "wz_intel_demo",
            "ext_sink",
            "ro_table",
            RelocKind::CoffRel32,
        ),
        (
            "x86_64-apple-darwin",
            "_wz_intel_demo",
            "_ext_sink",
            "_ro_table",
            RelocKind::CallRel32,
        ),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);
        let got_line = if target.object_format() == ObjectFormat::Coff {
            format!("mov r9, qword ptr [rip + {ro_sym}]")
        } else {
            format!("mov r9, qword ptr [rip + {ext_sym}@GOTPCREL]")
        };
        mb.add_global_asm(format!(
            r#"
            .text
            .globl {fn_sym}
            {fn_sym}:
                endbr64
                push rbp
                mov rbp, rsp
                pxor xmm0, xmm0
                xorps xmm1, xmm1
                xorpd xmm2, xmm2
                movq xmm3, rdi
                movq rax, xmm3
                movd xmm4, eax
                movd ecx, xmm4
                movaps xmm5, xmm0
                movups xmm6, xmm1
                movdqa xmm7, xmm2
                movdqu xmm8, xmm5
                xor eax, eax
                mov rcx, 8
            1:
                add rax, rcx
                pause
                dec rcx
                jnz 1b
                cmp rax, 10
                cmovg rax, rcx
                setne dl
                movzx eax, dl
                imul rax, rax, 3
                imul rax, rcx
                bswap rax
                shl rax, 2
                shr rax, 1
                sar rax, 1
                rol rax, 3
                ror rax, 3
                bt rax, 1
                bts rax, 2
                btr rax, 2
                btc rax, 3
                bsf r8, rax
                bsr r8, rax
                lea rdx, [rip + {ro_sym}]
                {got_line}
                lock xadd qword ptr [rbp - 8], rax
                lock cmpxchg qword ptr [rbp - 8], rdx
                call {ext_sym}
                vzeroupper
                pop rbp
                ret

            .rodata
            .balign 8
            {ro_sym}:
                .quad 0x1122334455667788
            "#
        ));
        let module = mb.finish();
        let (compiled, obj_bytes) = compile_and_emit_object(&module);

        assert_eq!(compiled.global_asm_functions.len(), 1);
        let gf = &compiled.global_asm_functions[0];
        assert_eq!(gf.name, fn_sym);
        assert_eq!(gf.linkage, ObjLinkage::Global);
        assert!(
            gf.relocs.iter().any(|r| r.kind == expected_call_reloc),
            "expected {expected_call_reloc:?} in {:?} for {triple}",
            gf.relocs
        );

        let parsed = object::File::parse(obj_bytes.as_slice())
            .unwrap_or_else(|e| panic!("object::File::parse failed for {triple}: {e}"));
        assert!(
            parsed.symbols().any(|s| s.name() == Ok(fn_sym)),
            "missing exported function `{fn_sym}` in {triple}"
        );
    }
}

#[test]
fn att_and_intel_syntax_produce_bit_identical_machine_code() {
    for triple in [
        "x86_64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "x86_64-apple-darwin",
    ] {
        let asm = r#"
            .text
            .globl fn_intel
            fn_intel:
                push rbp
                mov rbp, rsp
                xor eax, eax
                mov rcx, 16
            1:
                add rax, qword ptr [rdi + rcx*8 - 8]
                dec rcx
                jnz 1b
                lea rdx, [rip + shared_ro]
                movzx r8d, byte ptr [rdx]
                movsxd r8, r8d
                add rax, r8
                call ext_helper
                pop rbp
                ret

            .att_syntax
            .globl fn_att
            fn_att:
                pushq %rbp
                movq %rsp, %rbp
                xorl %eax, %eax
                movq $16, %rcx
            1:
                addq -8(%rdi,%rcx,8), %rax
                decq %rcx
                jnz 1b
                leaq shared_ro(%rip), %rdx
                movzbl (%rdx), %r8d
                movslq %r8d, %r8
                addq %r8, %rax
                callq ext_helper
                popq %rbp
                retq

            .intel_syntax noprefix
            .globl fn_intel_after_switch
            fn_intel_after_switch:
                mov rax, rdi
                ret

            .rodata
            shared_ro:
                .byte 42
        "#;

        let compiled = compile_global_asm_only(triple, asm).expect("assemble mixed Intel/AT&T");
        assert_eq!(compiled.global_asm_functions.len(), 3);
        let f_intel = &compiled.global_asm_functions[0];
        let f_att = &compiled.global_asm_functions[1];
        let f_after = &compiled.global_asm_functions[2];

        assert_eq!(f_intel.name, "fn_intel");
        assert_eq!(f_att.name, "fn_att");
        assert_eq!(f_after.name, "fn_intel_after_switch");
        assert_eq!(
            f_intel.bytes, f_att.bytes,
            "Intel and AT&T functions must assemble to bit-identical bytes on {triple}"
        );
        assert_eq!(f_intel.relocs, f_att.relocs);
        assert!(!f_after.bytes.is_empty());
    }
}

#[test]
fn elf_data_sections_directives_cfi_and_weak_externs() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let weak_ext_id = mb.declare_extern(
        "__start_custom_sec",
        Signature::new(vec![], vec![], CallingConv::C),
    );
    mb.add_global_asm(
        r#"
        // Line comment and /* block comment */ check
        /* Multi-line
           block comment */
        .set MAGIC_VAL, (1 << 8) + 0x55
        .equ HALF_VAL, MAGIC_VAL / 2
        STRIDE = 16

        .weak __start_custom_sec
        .weak __stop_custom_sec
        .hidden hidden_fn
        .protected prot_data

        .section .text.custom,"ax",@progbits
        .globl hidden_fn
        .type hidden_fn, @function
        .align 32
        hidden_fn:
            .cfi_startproc
            .cfi_def_cfa_offset 16
            mov eax, MAGIC_VAL
            .byte 0x90
            ret
            .cfi_endproc
        .size hidden_fn, .-hidden_fn

        .rodata
        .align 16
        .globl ro_bundle
        .type ro_bundle, @object
        ro_bundle:
            .byte 1, 2
            .word 0x1234
            .long hidden_fn - .
            .long hidden_fn
            .quad hidden_fn + 4
            .ascii "AB"
            .asciz "CD"
            .zero 4
            .fill 2, 2, 0xBEEF

        .data
        .globl prot_data
        prot_data:
            .quad HALF_VAL, STRIDE

        .bss
        .globl bss_buf
        .p2align 4
        bss_buf:
            .space 64

        .comm common_buf, 32, 16
        .lcomm local_bss, 24, 8

        .tdata
        .globl tls_init_var
        tls_init_var:
            .quad 0xCAFEBABE

        .tbss
        .globl tls_zero_var
        tls_zero_var:
            .zero 8

        .pushsection .init_array,"aw",@init_array
            .quad hidden_fn
        .popsection

        .section .note.GNU-stack,"",@progbits
        "#,
    );
    let module = mb.finish();
    let (compiled, obj_bytes) = compile_and_emit_object(&module);

    // Function checks.
    assert_eq!(compiled.global_asm_functions.len(), 1);
    let gf = &compiled.global_asm_functions[0];
    assert_eq!(gf.name, "hidden_fn");
    assert_eq!(gf.linkage, ObjLinkage::Global);
    assert_eq!(gf.visibility, ObjVisibility::Hidden);
    assert_eq!(gf.section_override.as_deref(), Some(".text.custom"));
    assert_eq!(gf.align, 32);

    // Data checks.
    let find_data = |name: &str| {
        compiled
            .global_asm_data
            .iter()
            .find(|d| d.name == name)
            .unwrap_or_else(|| panic!("missing data symbol `{name}`"))
    };
    let ro = find_data("ro_bundle");
    assert_eq!(ro.align, 16);
    assert_eq!(ro.section, SectionKind::Rodata);
    // `.byte 1,2` (2B) + `.word 0x1234` (2B) + `.long pcrel` (4B) + `.long abs32` (4B)
    // + `.quad abs64` (8B) + `"AB"` (2B) + `"CD\0"` (3B) + `.zero 4` (4B) + `.fill 2,2,0xBEEF` (4B) = 33B.
    assert_eq!(ro.bytes.len(), 33);
    assert_eq!(&ro.bytes[0..4], &[1, 2, 0x34, 0x12]);
    assert_eq!(&ro.bytes[20..25], b"ABCD\0");
    assert_eq!(&ro.bytes[25..29], &[0, 0, 0, 0]);
    assert_eq!(&ro.bytes[29..33], &[0xEF, 0xBE, 0xEF, 0xBE]);
    assert_eq!(ro.relocs.len(), 3);
    assert_eq!(ro.relocs[0].kind, RelocKind::PcRel32);
    assert_eq!(ro.relocs[0].offset, 4);
    assert_eq!(ro.relocs[1].kind, RelocKind::Abs32);
    assert_eq!(ro.relocs[1].offset, 8);
    assert_eq!(ro.relocs[2].kind, RelocKind::Abs64);
    assert_eq!(ro.relocs[2].offset, 12);
    assert_eq!(ro.relocs[2].addend, 4);

    let prot = find_data("prot_data");
    assert_eq!(prot.visibility, ObjVisibility::Protected);
    assert_eq!(
        &prot.bytes[0..8],
        &((0x155u64 / 2).to_le_bytes())
    );
    assert_eq!(&prot.bytes[8..16], &16u64.to_le_bytes());

    let bss = find_data("bss_buf");
    assert_eq!(bss.section, SectionKind::Bss);
    assert_eq!(bss.zero_fill_len, 64);
    assert_eq!(bss.align, 16);

    let comm = find_data("common_buf");
    assert_eq!(comm.linkage, ObjLinkage::Common);
    assert_eq!(comm.zero_fill_len, 32);
    assert_eq!(comm.align, 16);

    let lcomm = find_data("local_bss");
    assert_eq!(lcomm.linkage, ObjLinkage::Local);
    assert_eq!(lcomm.zero_fill_len, 24);
    assert_eq!(lcomm.align, 8);

    assert_eq!(find_data("tls_init_var").section, SectionKind::TlsData);
    assert_eq!(find_data("tls_zero_var").section, SectionKind::TlsBss);
    assert!(
        compiled
            .global_asm_data
            .iter()
            .any(|d| d.section == SectionKind::InitArray)
    );

    // Weak externs: IR-declared `__start_custom_sec` -> `global_asm_weak_externs`;
    // undeclared `__stop_custom_sec` -> `global_asm_externs` with `weak_import: true`.
    assert_eq!(
        compiled.global_asm_weak_externs,
        vec![SymRef((weak_ext_id.index() + 1) as u32)]
    );
    assert!(
        compiled
            .global_asm_externs
            .iter()
            .any(|e| e.name == "__stop_custom_sec" && e.weak_import)
    );

    let parsed = object::File::parse(obj_bytes.as_slice()).expect("parse ELF object");
    assert!(
        parsed
            .section_by_name(".text.custom")
            .is_some_and(|s| s.size() > 0)
    );
    assert!(
        parsed
            .section_by_name(".init_array")
            .is_some_and(|s| s.size() == 8)
    );
}

#[test]
fn coff_def_seh_crt_xcu_and_rva_directives() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    mb.add_global_asm(
        r#"
        .text
        .def win_seh_fn; .scl 2; .type 32; .endef
        .globl win_seh_fn
        .align 16
        .seh_proc win_seh_fn
        win_seh_fn:
            push rbp
            .seh_pushreg rbp
            sub rsp, 32
            .seh_stackalloc 32
            .seh_setframe rbp, 0
            .seh_savereg rbx, 16
            .seh_savexmm xmm6, 0
            .seh_endprologue
            mov rax, qword ptr gs:[0x30]
            add rsp, 32
            pop rbp
            ret
            .seh_endproc

        .section .rdata,"dr"
        .globl rva_table
        rva_table:
            .rva win_seh_fn
            .long win_seh_fn - .
            .quad win_seh_fn + 8

        .section .CRT$XCU,"dr"
            .quad win_seh_fn
        "#,
    );
    let module = mb.finish();
    let (compiled, obj_bytes) = compile_and_emit_object(&module);

    assert_eq!(compiled.global_asm_functions.len(), 1);
    assert_eq!(compiled.global_asm_functions[0].align, 16);

    let rva_tbl = compiled
        .global_asm_data
        .iter()
        .find(|d| d.name == "rva_table")
        .expect("rva_table");
    assert_eq!(rva_tbl.relocs.len(), 3);
    assert_eq!(rva_tbl.relocs[0].kind, RelocKind::CoffAddr32Nb);
    assert_eq!(rva_tbl.relocs[1].kind, RelocKind::PcRel32);
    assert_eq!(rva_tbl.relocs[2].kind, RelocKind::Abs64);
    assert_eq!(rva_tbl.relocs[2].addend, 8);

    let ctor = compiled
        .global_asm_data
        .iter()
        .find(|d| d.section_override.as_deref() == Some(".CRT$XCU"))
        .expect(".CRT$XCU ctor entry");
    assert_eq!(ctor.section, SectionKind::InitArray);

    let parsed = object::File::parse(obj_bytes.as_slice()).expect("parse COFF object");
    assert!(
        parsed
            .section_by_name(".CRT$XCU")
            .is_some_and(|s| s.size() == 8)
    );
    assert!(parsed.symbols().any(|s| s.name() == Ok("win_seh_fn")));
}

#[test]
fn macho_align_log2_retained_section_and_subtractor64() {
    let target = TargetSpec::parse("x86_64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    mb.add_global_asm(
        r#"
        .section __TEXT,__text,regular,pure_instructions
        .private_extern _macho_fn
        .align 4
        _macho_fn:
            mov eax, 7
            ret

        .section __DATA,__ctor_force,regular,no_dead_strip
        .align 3
        _macho_rel_tbl:
            .quad _macho_fn - .
        .subsections_via_symbols
        "#,
    );
    let module = mb.finish();
    let (compiled, obj_bytes) = compile_and_emit_object(&module);

    assert_eq!(compiled.global_asm_functions.len(), 1);
    let gf = &compiled.global_asm_functions[0];
    assert_eq!(gf.name, "_macho_fn");
    assert_eq!(gf.linkage, ObjLinkage::Global);
    assert_eq!(gf.visibility, ObjVisibility::Hidden);
    assert_eq!(gf.align, 16);

    assert_eq!(compiled.global_asm_data.len(), 1);
    let gd = &compiled.global_asm_data[0];
    assert_eq!(gd.name, "_macho_rel_tbl");
    assert!(gd.retained);
    assert_eq!(gd.align, 8);
    assert_eq!(gd.relocs.len(), 2);
    assert_eq!(gd.relocs[0].kind, RelocKind::Subtractor64);
    assert_eq!(gd.relocs[0].addend, 0);
    assert_eq!(gd.relocs[1].kind, RelocKind::Abs64);

    let parsed = object::File::parse(obj_bytes.as_slice()).expect("parse Mach-O object");
    assert!(parsed.symbols().any(|s| s.name() == Ok("_macho_fn")));
}

#[test]
fn fail_closed_on_unknown_instructions_directives_and_invalid_operands() {
    let bad_cases = [
        (
            "x86_64-unknown-linux-gnu",
            ".text\n.globl f\nf:\n  totally_bogus_inst rax, rbx\n  ret",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ".totally_bogus_directive 123",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ".rodata\ntbl:\n  .rva foo",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ".text\n.seh_proc f\nf:\n  ret\n.seh_endproc",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ".text\n.globl f\nf:\n  mov eax, rbx\n  ret",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ".text\n.globl f\nf:\n  mov [rdi], 0\n  ret",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ".text\n.globl f\nf:\n  jmp 9f\n  ret",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ".text\n/* unterminated comment\nf:\n  ret",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ".text\n.globl dup\ndup:\n  ret\n.globl dup\ndup:\n  ret",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ".data\nhuge:\n  .zero 33554432",
        ),
    ];

    for (triple, asm) in bad_cases {
        let res = compile_global_asm_only(triple, asm);
        assert!(
            res.is_err(),
            "expected fail-closed error for `{asm}` on {triple}, got Ok"
        );
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
fn native_win64_exec_global_asm_loop_call_rodata_and_att_switch() {
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};
    use wz_ir::{FunctionMeta, ICmpPred, TypeId};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // IR-defined helper called BY `global_asm!`: `rust_triple(x: i64) -> i64 = 3 * x`.
    let triple_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let mut triple_meta = FunctionMeta::new(target.features);
    triple_meta.linkage = Linkage::External;
    let triple_id = mb.declare_function_with_meta("rust_triple", triple_sig, triple_meta);
    {
        let mut fb = mb.build_function(triple_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let x2 = fb.add(x, x);
        let x3 = fb.add(x2, x);
        fb.ret(&[x3]);
        fb.finish();
    }

    // Extern declarations promoted in-place by `global_asm!` definitions.
    let gasm_compute_id = mb.declare_extern(
        "gasm_compute",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let gasm_att_double_id = mb.declare_extern(
        "gasm_att_double",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );

    // Module-level `global_asm!` with Intel sum loop + call to IR `rust_triple` + `.rodata`
    // RIP-relative load + `.att_syntax` function + switch back to `.intel_syntax noprefix`.
    mb.add_global_asm(
        r#"
        .text
        .globl gasm_compute
        gasm_compute:
            sub rsp, 40
            xor eax, eax
            test rcx, rcx
            jle 2f
        1:
            add rax, rcx
            dec rcx
            jnz 1b
        2:
            mov rcx, rax
            call rust_triple
            add rax, qword ptr [rip + gasm_bias]
            add rsp, 40
            ret

        .att_syntax
        .globl gasm_att_double
        gasm_att_double:
            leaq 7(%rcx,%rcx,1), %rax
            retq
        .intel_syntax noprefix

        .rodata
        .align 8
        gasm_bias:
            .quad 1000
        "#,
    );

    // `main() -> i32`:
    //   gasm_compute(10) = 3 * sum(1..=10) + 1000 = 3 * 55 + 1000 = 1165
    //   gasm_att_double(1165) = 2 * 1165 + 7 = 2337
    // Returns 0 on exact match, else non-zero.
    let main_sig = Signature::new(vec![], vec![TypeId::I32], CallingConv::C);
    let mut main_meta = FunctionMeta::new(target.features);
    main_meta.linkage = Linkage::External;
    let main_id = mb.declare_function_with_meta("main", main_sig, main_meta);
    {
        let mut fb = mb.build_function(main_id);
        let entry = fb.create_block();
        let ok_bb = fb.create_block();
        let fail_bb = fb.create_block();
        fb.switch_to_block(entry);
        let ten = fb.const_int(TypeId::I64, 10);
        let step1 = fb
            .call(gasm_compute_id, &[ten], TypeId::I64, None, None)
            .unwrap();
        let step2 = fb
            .call(gasm_att_double_id, &[step1], TypeId::I64, None, None)
            .unwrap();
        let expected = fb.const_int(TypeId::I64, 2337);
        let eq = fb.icmp(ICmpPred::Eq, step2, expected);
        fb.branch(eq, ok_bb, fail_bb);

        fb.switch_to_block(ok_bb);
        let zero = fb.const_int(TypeId::I32, 0);
        fb.ret(&[zero]);

        fb.switch_to_block(fail_bb);
        let one = fb.const_int(TypeId::I32, 1);
        fb.ret(&[one]);
        fb.finish();
    }

    let module = mb.finish();
    let (_, obj_bytes) = compile_and_emit_object(&module);

    let dir = std::env::temp_dir().join(format!(
        "wz_x86_64_gasm_win64_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let obj_path = dir.join("gasm_test.obj");
    let exe_path = dir.join("gasm_test.exe");
    std::fs::write(&obj_path, &obj_bytes).expect("write COFF .obj");

    let link_out = Command::new("link.exe")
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
        link_out.status.success(),
        "MSVC link.exe failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(&exe_path).output().expect("run linked .exe");
    let code = run_out.status.code().expect("process exit code");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(code, 0, "native Win64 global_asm execution returned {code}");
}
