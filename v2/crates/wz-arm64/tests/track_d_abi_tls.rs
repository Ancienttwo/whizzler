//! Track D (`TS-1731`) tests for `wz-arm64`:
//! - Linux AAPCS64, Apple Darwin ARM64, and Windows ARM64 C-variadic `VaStart` & prologues
//! - Windows ARM64 variadic FP/vector args passed in GPRs `x0..x7` / 8B stack slots
//! - Soft-float `f128` (`q0`/`q1` -> `q0`) arithmetic, bit-ops, compares, and casts
//! - ELF64 `TLSDESC` 4-instruction relocation sequence (`addend == 0` on `Arm64TlsGdCall`)
//! - Windows ARM64 COFF TLS (`x18` TEB + `_tls_index` + `CoffArm64SecRelHigh12A`/`Low12A`)

use wz_ir::{
    CallingConv, DataSection, FCmpPred, InstFlags, Linkage, ModuleBuilder, Opcode, Signature,
    TypeId,
};
use wz_obj::RelocKind as ObjRelocKind;
use wz_target::{ObjectFormat, Os, TargetSpec};

use wz_arm64::abi::{ArgLoc, Part, plan_args_for_os, type_parts};
use wz_arm64::enc::{Assembler, Gpr, RelocKind, SymRef};
use wz_arm64::regs::{pv, px};
use wz_arm64::{ModuleCtx, compile_module};

fn compile_mod(m: &wz_ir::Module) -> wz_arm64::CompiledModule {
    let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
    let data_base = m.func_index.len() as u32;
    let data_syms: Vec<SymRef> = (0..m.data_objects.len())
        .map(|i| SymRef(data_base + i as u32))
        .collect();
    let extern_data: Vec<bool> = m
        .data_objects
        .iter()
        .map(|d| d.linkage == Linkage::External)
        .collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &extern_data,
        first_free_sym: data_base + m.data_objects.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    compile_module(m, &ctx).expect("compile_module must succeed")
}

#[test]
fn linux_darwin_and_windows_arm64_va_start_and_abi() {
    let mut sig = Signature::new(
        vec![TypeId::I64, TypeId::F64],
        vec![TypeId::I32],
        CallingConv::C,
    );
    sig.variadic = true;

    // 1. Linux AAPCS64 variadic: 32-byte __va_list + save area for unused x{ngrn}..x7 & q{nsrn}..q7.
    let linux = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(linux);
    let fid = mb.declare_function_sig("va_linux", sig.clone());
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ap = fb.create_slot(32, 8);
        let ap_ptr = fb.addr_of_slot(ap);
        fb.va_start(ap_ptr);
        let offs_off = fb.const_int(TypeId::I64, 24);
        let gr_offs_ptr = fb.ptr_offset(ap_ptr, offs_off);
        let gr_offs = fb.load(gr_offs_ptr, TypeId::I32, 4);
        fb.ret(&[gr_offs]);
    }
    let m_linux = mb.finish();
    let c_linux = compile_mod(&m_linux);
    assert_eq!(c_linux.functions.len(), 1);
    assert!(
        c_linux.functions[0].bytes.len() >= 16 * 4,
        "Linux AAPCS64 variadic prologue + va_start should emit register saves and 32B tag writes"
    );

    // 2. Apple Darwin ARM64 variadic: no register save area; `va_list` is `char*`.
    let darwin = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb_d = ModuleBuilder::new(darwin);
    let dfid = mb_d.declare_function_sig("va_darwin", sig.clone());
    {
        let mut fb = mb_d.build_function(dfid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ap = fb.create_slot(8, 8);
        let ap_ptr = fb.addr_of_slot(ap);
        fb.va_start(ap_ptr);
        let p = fb.load(ap_ptr, TypeId::PTR, 8);
        let v = fb.load(p, TypeId::I32, 4);
        fb.ret(&[v]);
    }
    let m_darwin = mb_d.finish();
    let c_darwin = compile_mod(&m_darwin);
    assert_eq!(c_darwin.functions.len(), 1);
    assert!(!c_darwin.functions[0].bytes.is_empty());

    // 3. Windows ARM64 variadic: FP args pass in GPRs `x0..x7` / 8B stack slots!
    let win_plan = plan_args_for_os(
        Os::Windows,
        &sig,
        &[TypeId::I64, TypeId::F64, TypeId::F64],
        2,
    )
    .expect("Windows ARM64 variadic FP args must succeed");
    assert_eq!(win_plan.args[0], vec![ArgLoc::Reg(px(0))]);
    assert_eq!(win_plan.args[1], vec![ArgLoc::Reg(px(1))]);
    assert_eq!(win_plan.args[2], vec![ArgLoc::Reg(px(2))]);

    let win = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut mb_w = ModuleBuilder::new(win);
    let wfid = mb_w.declare_function_sig("va_win", sig);
    {
        let mut fb = mb_w.build_function(wfid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ap = fb.create_slot(8, 8);
        let ap_ptr = fb.addr_of_slot(ap);
        fb.va_start(ap_ptr);
        let p = fb.load(ap_ptr, TypeId::PTR, 8);
        let v = fb.load(p, TypeId::I32, 4);
        fb.ret(&[v]);
    }
    let m_win = mb_w.finish();
    let c_win = compile_mod(&m_win);
    assert_eq!(c_win.functions.len(), 1);
    assert!(!c_win.functions[0].bytes.is_empty());
}

#[test]
fn arm64_f128_q0_q1_abi_and_soft_float_libcalls() {
    assert_eq!(type_parts(TypeId::F128).unwrap(), vec![Part::Vec]);
    let sig = Signature::new(
        vec![TypeId::F128, TypeId::F128],
        vec![TypeId::F128],
        CallingConv::C,
    );
    for os in [Os::Linux, Os::MacOs] {
        let plan = plan_args_for_os(os, &sig, &sig.params, 2).unwrap();
        assert_eq!(plan.args[0], vec![ArgLoc::Reg(pv(0))]);
        assert_eq!(plan.args[1], vec![ArgLoc::Reg(pv(1))]);
    }

    for target_str in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
        let target = TargetSpec::parse(target_str).unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "f128_arith",
            vec![TypeId::F128, TypeId::F128],
            vec![TypeId::F128],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let a = fb.param(0);
            let b = fb.param(1);
            let s = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
            let neg = fb.unop(Opcode::FNeg, InstFlags::NONE, s);
            let abs = fb.unop(Opcode::FAbs, InstFlags::NONE, neg);
            let lt = fb.fcmp(FCmpPred::Olt, a, abs);
            let chosen = fb.select(lt, abs, neg);
            fb.ret(&[chosen]);
        }
        let m = mb.finish();
        let compiled = compile_mod(&m);
        assert_eq!(compiled.functions.len(), 1);
        assert!(
            compiled.functions[0]
                .relocs
                .iter()
                .any(|r| r.kind == ObjRelocKind::Arm64Call26),
            "expected TF libcall Arm64Call26 relocations for {target_str}"
        );
    }
}

#[test]
fn arm64_elf_tlsdesc_and_windows_coff_tls_relocations() {
    // 1. Direct assembler test for ELF64 TLSDESC 4-reloc sequence (`addend == 0` on Call!).
    let mut a = Assembler::new();
    let sym = SymRef(5);
    a.tls_elf_desc(Gpr::new(0), sym);
    let out = a.finish().unwrap();
    assert_eq!(out.code.len(), 24, "TLSDESC sequence must be 6 instructions (24 bytes)");
    assert_eq!(out.relocs.len(), 4);
    assert_eq!(out.relocs[0].kind, RelocKind::TlsGdPage21);
    assert_eq!(out.relocs[1].kind, RelocKind::TlsGdPageOff12);
    assert_eq!(out.relocs[2].kind, RelocKind::TlsGdAddLo12);
    assert_eq!(out.relocs[3].kind, RelocKind::TlsGdCall);
    assert_eq!(out.relocs[3].addend, 0);
    assert_eq!(
        out.relocs[3].to_obj_for(ObjectFormat::Elf).kind,
        ObjRelocKind::Arm64TlsGdCall
    );

    // 2. End-to-end Windows ARM64 COFF TLS (`x18` + `_tls_index` + SecRelHigh12A/Low12A).
    let win = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut mb_win = ModuleBuilder::new(win);
    let did_win = mb_win.add_data("win_tls_var", 8, DataSection::Tls, vec![0; 8]);
    let fid_win = mb_win.declare_function("get_win_tls", vec![], vec![TypeId::PTR], CallingConv::C);
    {
        let mut fb = mb_win.build_function(fid_win);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.addr_of_data(did_win);
        fb.ret(&[p]);
    }
    let m_win = mb_win.finish();
    let c_win = compile_mod(&m_win);
    let win_kinds: Vec<ObjRelocKind> = c_win.functions[0].relocs.iter().map(|r| r.kind).collect();
    assert!(win_kinds.contains(&ObjRelocKind::CoffArm64PageBaseRel21), "{win_kinds:?}");
    assert!(win_kinds.contains(&ObjRelocKind::CoffArm64PageOffset12L), "{win_kinds:?}");
    assert!(win_kinds.contains(&ObjRelocKind::CoffArm64SecRelHigh12A), "{win_kinds:?}");
    assert!(win_kinds.contains(&ObjRelocKind::CoffArm64SecRelLow12A), "{win_kinds:?}");
}

#[test]
fn windows_arm64_variadic_seh_xdata_accounts_for_64b_home_area() {
    use wz_obj::{
        DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions,
        SymbolDecl, SymbolKind, UnwindRecord, Visibility, WinArm64UnwindData, write_object,
    };

    let win = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut sig = Signature::new(vec![TypeId::I64], vec![TypeId::I32], CallingConv::C);
    sig.variadic = true;

    let mut mb = ModuleBuilder::new(win);
    let fid = mb.declare_function_sig("va_win_seh", sig);
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ap = fb.create_slot(8, 8);
        let ap_ptr = fb.addr_of_slot(ap);
        fb.va_start(ap_ptr);
        let p = fb.load(ap_ptr, TypeId::PTR, 8);
        let v = fb.load(p, TypeId::I32, 4);
        fb.ret(&[v]);
    }
    let m = mb.finish();
    let compiled = compile_mod(&m);
    assert_eq!(compiled.functions.len(), 1);
    let cf = &compiled.functions[0];

    let UnwindRecord::WinArm64Unwind {
        packed_or_xdata:
            WinArm64UnwindData::Extended {
                epilog_scopes,
                unwind_codes,
                ..
            },
        ..
    } = &cf.unwind
    else {
        panic!("expected Extended WinArm64Unwind record, got {:?}", cf.unwind);
    };

    // Prologue unwind codes (reversed order): after `SAVE_FPLR_X16` (0x81), must emit
    // 4 `NOP`s (0xE3) for `stp x0..x7` + `AllocS(4)` (0x04) for `sub sp, sp, #64` + `END` (0xE4).
    let prolog_end = unwind_codes
        .iter()
        .position(|&b| b == 0xE4)
        .expect("prologue must terminate with END (0xE4)");
    let prolog_codes = &unwind_codes[..=prolog_end];
    assert!(
        prolog_codes.ends_with(&[0x81, 0xE3, 0xE3, 0xE3, 0xE3, 0x04, 0xE4]),
        "expected SAVE_FPLR_X16 + 4 NOPs + AllocS(4) + END in prologue unwind codes, got {prolog_codes:#x?}"
    );

    // Epilogue unwind codes (forward order): right after `SAVE_FPLR_X16` (0x81) and before
    // `END` (0xE4), must emit `AllocS(4)` (0x04) for `add sp, sp, #64`.
    assert!(!epilog_scopes.is_empty(), "expected at least one epilogue scope");
    let ep_start = usize::from(epilog_scopes[0].start_index);
    let epilog_codes = &unwind_codes[ep_start..];
    assert!(
        epilog_codes.ends_with(&[0x81, 0x04, 0xE4]),
        "expected SAVE_FPLR_X16 + AllocS(4) + END in epilogue unwind codes, got {epilog_codes:#x?}"
    );

    // Serialize through `wz_obj::write_object` (running full COFF ARM64 `.xdata` validation).
    let mut obj = ObjectModule::new(win);
    obj.options = ObjectOptions::default();
    obj.functions.push(DefinedFunction {
        symbol: SymbolDecl {
            id: ObjSymbolId(0),
            name: "va_win_seh".to_owned(),
            linkage: ObjLinkage::Global,
            visibility: Visibility::Default,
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
    let coff_bytes = write_object(&win, &obj, &ObjectOptions::default())
        .expect("wz_obj::write_object must validate and emit COFF ARM64 variadic .xdata");
    assert!(coff_bytes.len() > 20);
    assert_eq!(
        u16::from_le_bytes([coff_bytes[0], coff_bytes[1]]),
        0xAA64,
        "COFF header must be IMAGE_FILE_MACHINE_ARM64"
    );
}

#[test]
fn arm64_f128_saturating_casts_emit_unord_bounds_and_fix_helpers() {
    let cases: &[(&str, Opcode, TypeId, &str)] = &[
        ("f128_to_i1_sat", Opcode::FPToSISat, TypeId::I1, "__fixtfsi"),
        ("f128_to_i8_sat", Opcode::FPToSISat, TypeId::I8, "__fixtfsi"),
        ("f128_to_i16_sat", Opcode::FPToSISat, TypeId::I16, "__fixtfsi"),
        ("f128_to_i32_sat", Opcode::FPToSISat, TypeId::I32, "__fixtfsi"),
        ("f128_to_i64_sat", Opcode::FPToSISat, TypeId::I64, "__fixtfdi"),
        ("f128_to_i128_sat", Opcode::FPToSISat, TypeId::I128, "__fixtfti"),
        ("f128_to_u8_sat", Opcode::FPToUISat, TypeId::I8, "__fixunstfsi"),
        ("f128_to_u32_sat", Opcode::FPToUISat, TypeId::I32, "__fixunstfsi"),
        ("f128_to_u64_sat", Opcode::FPToUISat, TypeId::I64, "__fixunstfdi"),
        ("f128_to_u128_sat", Opcode::FPToUISat, TypeId::I128, "__fixunstfti"),
    ];

    for target_str in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
        let target = TargetSpec::parse(target_str).unwrap();
        let mut mb = ModuleBuilder::new(target);
        for &(name, op, dst_ty, _) in cases {
            let fid = mb.declare_function(name, vec![TypeId::F128], vec![dst_ty], CallingConv::C);
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let out = fb.cast(op, x, dst_ty);
            fb.ret(&[out]);
        }
        let m = mb.finish();
        let compiled = compile_mod(&m);
        assert_eq!(compiled.functions.len(), cases.len());

        let helper_name = |sym_id: u32| -> Option<&str> {
            compiled
                .helper_externs
                .iter()
                .find(|h| h.sym.0 == sym_id)
                .map(|h| h.name.as_str())
        };

        for (cf, &(name, _, _, want_fix)) in compiled.functions.iter().zip(cases.iter()) {
            let called: Vec<&str> = cf
                .relocs
                .iter()
                .filter(|r| r.kind == ObjRelocKind::Arm64Call26)
                .filter_map(|r| helper_name(r.symbol.0))
                .collect();
            for req in ["__unordtf2", "__letf2", "__getf2", want_fix] {
                assert!(
                    called.contains(&req),
                    "{target_str} {name}: missing `{req}` call in {called:?}"
                );
            }
        }
    }
}

#[test]
fn windows_variadic_i128_uses_aligned_pairs_before_the_next_argument() {
    let mut sig = Signature::new(vec![TypeId::I64], vec![], CallingConv::C);
    sig.variadic = true;
    let args = [TypeId::I64, TypeId::I128, TypeId::I64];
    let plan = plan_args_for_os(Os::Windows, &sig, &args, 1).unwrap();
    assert_eq!(plan.args[1], [ArgLoc::Reg(px(2)), ArgLoc::Reg(px(3))]);
    assert_eq!(plan.args[2], [ArgLoc::Reg(px(4))]);

    let mut args = vec![TypeId::I64; 9];
    args.extend([TypeId::I128, TypeId::I64]);
    let plan = plan_args_for_os(Os::Windows, &sig, &args, 1).unwrap();
    assert_eq!(plan.args[9], [ArgLoc::Stack { off: 16, size: 8 }, ArgLoc::Stack { off: 24, size: 8 }]);
    assert_eq!(plan.args[10], [ArgLoc::Stack { off: 32, size: 8 }]);
}
