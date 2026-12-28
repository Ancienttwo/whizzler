//! Milestone 2B verification suite for `wz-x86_64`:
//! 1. Linux / non-Windows PIC `AddrOfGlobal` on external & interposable functions via GOT
//!    (`RelocKind::GotLoadPcRel32` / `R_X86_64_REX_GOTPCRELX`) while preserving COFF/non-PIC/local `lea`.
//! 2. Linux x86-64 General-Dynamic PIC TLS exact 16-byte linker-relaxable sequence
//!    (`66 48 8d 3d ... 66 66 48 e8 ...`) with `RelocKind::TlsGdX86` + `RelocKind::CallRel32`
//!    targeting lazy helper `__tls_get_addr`.
//! 3. Linux & macOS x86-64 inline 4096-byte page-touch stack probing for frames `>= 4096` bytes
//!    (unrolled `4096`/`8192` and looped `32768`, zero external `__chkstk`/`__rust_probestack`).
//! 4. DWARF CFI `CfiOp::Offset` emission for `PrologEvent::SaveXmm128` (`xmm0..15` -> DWARF regs
//!    `17..=32`) on `extern "win64"` and `CallingConv::PreserveAll` functions on ELF & Mach-O.

use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget};
use wz_ir::{
    DataSection, GlobalRef, InstFlags, Linkage, Module, ModuleBuilder, Opcode, Signature,
    StackSlot, TypeId, Visibility, verify_module,
};
use wz_obj::{
    CfiOp, DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
    ObjectOptions, RelocKind, Relocation, SectionKind, SymbolDecl, SymbolKind, UnwindRecord,
    Visibility as ObjVisibility, write_object,
};
use wz_regalloc::{AllocOutput, PRegSet, RegClass, RegallocOptions, SpillSlotDesc, SpillSlotTable};
use wz_target::{CallingConv, ObjectFormat, TargetSpec, X86_64Features};
use wz_x86_64::abi::AbiKind;
use wz_x86_64::emit::{EmitConfig, emit_function};
use wz_x86_64::enc::Assembler;
use wz_x86_64::enc::regs::{Gpr, Mem, VecReg};
use wz_x86_64::frame::FrameLayout;
use wz_x86_64::isel::{ModuleInfo, lower_function};
use wz_x86_64::regs::{env_for_func, preg_gpr, preg_xmm};
use wz_x86_64::unwind::{PrologEvent, build_dwarf_cfi_unwind, dwarf_xmm_reg_x86_64};
use wz_x86_64::vcode::{MKind, VCode};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

fn compile_and_write_object(
    ir: &Module,
    extern_data: &[bool],
    pic: bool,
) -> (CompiledModule, Vec<u8>) {
    verify_module(ir).expect("IR module must verify");
    let num_funcs = ir.func_index.len();
    let num_data = ir.data_objects.len();
    let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..num_data as u32)
        .map(|i| SymRef(num_funcs as u32 + i))
        .collect();
    let first_free_sym = (num_funcs + num_data) as u32;

    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data,
        first_free_sym,
        pic,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(ir, &ctx).expect("compile_module must succeed");

    let mut obj = ObjectModule::new(ir.target);
    let map_vis = |v: Visibility| match v {
        Visibility::Default => ObjVisibility::Default,
        Visibility::Hidden => ObjVisibility::Hidden,
        Visibility::Protected => ObjVisibility::Protected,
    };

    for (idx, entry) in ir.func_index.iter().enumerate() {
        let id = ObjSymbolId(func_syms[idx].0);
        match *entry {
            wz_ir::FuncEntry::Extern(ei) => {
                let ext = &ir.extern_funcs[ei as usize];
                obj.extern_symbols.push(SymbolDecl {
                    id,
                    name: ext.name.clone(),
                    linkage: ObjLinkage::External,
                    visibility: map_vis(ext.visibility),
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
                    Linkage::WeakAny
                    | Linkage::WeakOdr
                    | Linkage::LinkOnceAny
                    | Linkage::LinkOnceOdr => ObjLinkage::Weak,
                    _ => ObjLinkage::Global,
                };
                obj.functions.push(DefinedFunction {
                    symbol: SymbolDecl {
                        id,
                        name: f.name.clone(),
                        linkage,
                        visibility: map_vis(f.meta.visibility),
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

    let abs64_reloc = match ir.target.object_format() {
        ObjectFormat::Coff => RelocKind::CoffAddr64,
        ObjectFormat::Elf | ObjectFormat::MachO => RelocKind::Abs64,
        ObjectFormat::Wasm => unreachable!("x86_64 test never emits Wasm"),
    };
    for (idx, d) in ir.data_objects.iter().enumerate() {
        let id = ObjSymbolId(data_syms[idx].0);
        let is_tls = d.section == DataSection::Tls;
        if extern_data.get(idx).copied().unwrap_or(false) {
            obj.extern_symbols.push(SymbolDecl {
                id,
                name: d.name.clone(),
                linkage: ObjLinkage::External,
                visibility: map_vis(d.visibility),
                kind: if is_tls {
                    SymbolKind::Tls
                } else {
                    SymbolKind::Data
                },
                weak_import: false,
                verbatim_name: false,
            });
            continue;
        }
        let section = match d.section {
            DataSection::Rodata => SectionKind::Rodata,
            DataSection::Data => SectionKind::Data,
            DataSection::Bss => SectionKind::Bss,
            DataSection::Tls => SectionKind::TlsData,
            DataSection::InitArray => SectionKind::InitArray,
            DataSection::PgoCnt => SectionKind::Custom(".wz_pgo_cnt".to_owned()),
            DataSection::PgoMeta => SectionKind::Custom(".wz_pgo_meta".to_owned()),
        };
        let linkage = match d.linkage {
            Linkage::Internal | Linkage::Private => ObjLinkage::Local,
            Linkage::WeakAny
            | Linkage::WeakOdr
            | Linkage::LinkOnceAny
            | Linkage::LinkOnceOdr => ObjLinkage::Weak,
            _ => ObjLinkage::Global,
        };
        let relocs: Vec<Relocation> = d
            .relocs
            .iter()
            .map(|r| {
                let sym = match r.target {
                    GlobalRef::Func(fid) => ObjSymbolId(func_syms[fid.index()].0),
                    GlobalRef::Data(did) => ObjSymbolId(data_syms[did.index()].0),
                };
                Relocation {
                    offset: r.offset,
                    symbol: sym,
                    kind: abs64_reloc,
                    addend: r.addend,
                }
            })
            .collect();
        obj.data.push(DataObject {
            symbol: SymbolDecl {
                id,
                name: d.name.clone(),
                linkage,
                visibility: map_vis(d.visibility),
                kind: if is_tls {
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
            relocs,
            address_significant: true,
            comdat: None,
            section_override: None,
        });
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

    let bytes =
        write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object must succeed");
    (compiled, bytes)
}

fn minimal_ret_vcode() -> (VCode, AllocOutput) {
    let mut vc = VCode::new();
    let b0 = vc.begin_block(0);
    vc.push_inst(MKind::Ret, &[]);
    vc.end_block(b0, &[]);
    vc.finalize_preds();
    let mut alloc = AllocOutput::default();
    let env = env_for_func(
        AbiKind::SysV64,
        CallingConv::SysV64,
        X86_64Features::baseline(),
        false,
    );
    wz_regalloc::allocate_into(&vc, &env, &RegallocOptions::default(), &mut alloc)
        .expect("regalloc");
    (vc, alloc)
}

// =============================================================================
// 1. Linux / non-Windows PIC `AddrOfGlobal` on External & Interposable Functions
// =============================================================================

#[test]
fn linux_pic_addr_of_func_uses_got_and_windows_coff_uses_rel32() {
    let build_mod = |triple: &str, cc: CallingConv| {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ext_fn = mb.declare_extern("ext_cb", Signature::new(vec![], vec![TypeId::I64], cc));
        let pub_fn = mb.declare_function("pub_cb", vec![], vec![TypeId::I64], cc);
        let weak_fn = mb.declare_function("weak_cb", vec![], vec![TypeId::I64], cc);
        let local_fn = mb.declare_function("local_cb", vec![], vec![TypeId::I64], cc);
        let hidden_fn = mb.declare_function("hidden_cb", vec![], vec![TypeId::I64], cc);

        for (fid, linkage, vis) in [
            (pub_fn, Linkage::External, Visibility::Default),
            (weak_fn, Linkage::WeakAny, Visibility::Default),
            (local_fn, Linkage::Internal, Visibility::Default),
            (hidden_fn, Linkage::External, Visibility::Hidden),
        ] {
            let mut fb = mb.build_function(fid);
            fb.func_mut().meta.linkage = linkage;
            fb.func_mut().meta.visibility = vis;
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c = fb.const_int(TypeId::I64, 1);
            fb.ret(&[c]);
            fb.finish();
        }

        let mut getters = Vec::new();
        for (name, target_fn) in [
            ("addr_ext", ext_fn),
            ("addr_pub", pub_fn),
            ("addr_weak", weak_fn),
            ("addr_local", local_fn),
            ("addr_hidden", hidden_fn),
        ] {
            let gid = mb.declare_function(name, vec![], vec![TypeId::PTR], cc);
            let mut fb = mb.build_function(gid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_func(target_fn);
            fb.ret(&[p]);
            fb.finish();
            getters.push((name, gid));
        }
        (mb.finish(), getters)
    };

    // (a) Linux ELF64 PIC (`pic = true`): external & interposable functions use GOT (`GotLoadPcRel32`),
    //     while internal & hidden defined functions use direct RIP-relative `lea` (`PcRel32`).
    {
        let (module, getters) = build_mod("x86_64-unknown-linux-gnu", CallingConv::SysV64);
        let (compiled, obj_bytes) = compile_and_write_object(&module, &[], true);

        for (name, gid) in &getters {
            let cf = compiled
                .functions
                .iter()
                .find(|c| c.func == *gid)
                .expect("compiled getter");
            assert_eq!(cf.relocs.len(), 1, "{name}: expected 1 relocation");
            let expect_got = matches!(*name, "addr_ext" | "addr_pub" | "addr_weak");
            if expect_got {
                assert_eq!(
                    cf.relocs[0].kind,
                    RelocKind::GotLoadPcRel32,
                    "{name}: Linux PIC must use GotLoadPcRel32, got {:?}",
                    cf.relocs[0].kind
                );
                // `mov rax, [rip + sym@GOTPCREL]` -> opcode `0x8B` two bytes before disp32.
                let off = cf.relocs[0].offset as usize;
                assert_eq!(
                    cf.bytes[off - 2],
                    0x8B,
                    "{name}: expected GOT mov (0x8B) before disp32: {:02X?}",
                    cf.bytes
                );
            } else {
                assert_eq!(
                    cf.relocs[0].kind,
                    RelocKind::PcRel32,
                    "{name}: local/hidden defined func must use PcRel32, got {:?}",
                    cf.relocs[0].kind
                );
                let off = cf.relocs[0].offset as usize;
                assert_eq!(
                    cf.bytes[off - 2],
                    0x8D,
                    "{name}: expected direct lea (0x8D) before disp32: {:02X?}",
                    cf.bytes
                );
            }
        }

        let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
        let text = parsed.section_by_name(".text").unwrap();
        let reloc_by_sym = |sym_name: &str| {
            text.relocations()
                .find_map(|(_, rel)| {
                    if let RelocationTarget::Symbol(sid) = rel.target()
                        && parsed.symbol_by_index(sid).ok()?.name().ok()? == sym_name
                    {
                        return Some(rel.flags());
                    }
                    None
                })
                .unwrap_or_else(|| panic!("missing ELF relocation for `{sym_name}`"))
        };
        for sym in ["ext_cb", "pub_cb", "weak_cb"] {
            assert_eq!(
                reloc_by_sym(sym),
                RelocationFlags::Elf {
                    r_type: object::elf::R_X86_64_REX_GOTPCRELX
                },
                "expected R_X86_64_REX_GOTPCRELX for `{sym}`"
            );
        }
        for sym in ["local_cb", "hidden_cb"] {
            assert_eq!(
                reloc_by_sym(sym),
                RelocationFlags::Elf {
                    r_type: object::elf::R_X86_64_PC32
                },
                "expected R_X86_64_PC32 for `{sym}`"
            );
        }
    }

    // (b) Linux ELF64 non-PIC (`pic = false`): all function addresses use direct `PcRel32`.
    {
        let (module, getters) = build_mod("x86_64-unknown-linux-gnu", CallingConv::SysV64);
        let (compiled, _) = compile_and_write_object(&module, &[], false);
        for (name, gid) in &getters {
            let cf = compiled.functions.iter().find(|c| c.func == *gid).unwrap();
            assert_eq!(cf.relocs.len(), 1);
            assert_eq!(
                cf.relocs[0].kind,
                RelocKind::PcRel32,
                "{name}: non-PIC Linux must use direct PcRel32"
            );
        }
    }

    // (c) Windows COFF (`pic = true`): all function addresses still use direct `CoffRel32` (`lea`).
    {
        let (module, getters) = build_mod("x86_64-pc-windows-msvc", CallingConv::Win64);
        let (compiled, _) = compile_and_write_object(&module, &[], true);
        for (name, gid) in &getters {
            let cf = compiled.functions.iter().find(|c| c.func == *gid).unwrap();
            assert_eq!(cf.relocs.len(), 1);
            assert_eq!(
                cf.relocs[0].kind,
                RelocKind::CoffRel32,
                "{name}: Windows COFF must keep CoffRel32"
            );
            let off = cf.relocs[0].offset as usize;
            assert_eq!(cf.bytes[off - 2], 0x8D, "{name}: Windows COFF must emit lea");
        }
    }

    // (d) Intel macOS Mach-O (`pic = true`): external function uses `GotLoadPcRel32` (`X86_64_RELOC_GOT_LOAD`).
    {
        let (module, getters) = build_mod("x86_64-apple-darwin", CallingConv::SysV64);
        let (compiled, obj_bytes) = compile_and_write_object(&module, &[], true);
        let ext_gid = getters[0].1;
        let cf = compiled
            .functions
            .iter()
            .find(|c| c.func == ext_gid)
            .unwrap();
        assert_eq!(cf.relocs[0].kind, RelocKind::GotLoadPcRel32);
        let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
        let text = parsed.section_by_name("__text").unwrap();
        assert!(text.relocations().any(|(_, rel)| {
            matches!(
                rel.flags(),
                RelocationFlags::MachO {
                    r_type: object::macho::X86_64_RELOC_GOT_LOAD,
                    r_pcrel: true,
                    r_length: 2,
                }
            )
        }));
    }
}

// =============================================================================
// 2. Linux x86-64 General-Dynamic PIC TLS (`R_X86_64_TLSGD` + `__tls_get_addr`)
// =============================================================================

#[test]
fn linux_pic_tls_general_dynamic_emits_16byte_relaxable_sequence() {
    const EXPECTED_GD_SEQ: [u8; 16] = [
        0x66, 0x48, 0x8D, 0x3D, 0x00, 0x00, 0x00, 0x00, // data16 lea rdi, [rip + sym@TLSGD]
        0x66, 0x66, 0x48, 0xE8, 0x00, 0x00, 0x00, 0x00, // data16 data16 rex.W call __tls_get_addr@PLT
    ];

    for triple in ["x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl"] {
        for is_extern in [false, true] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut mb = ModuleBuilder::new(target);
            let tls_var = mb.add_data(
                "dyn_tls_slot",
                8,
                DataSection::Tls,
                123i64.to_le_bytes().to_vec(),
            );
            // Keep `arg` live across the TLS call so CallClobberSet + 16B stack alignment are exercised.
            let fid = mb.declare_function(
                "read_pic_tls",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::SysV64,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let x = fb.param(0);
                let ptr = fb.addr_of_data(tls_var);
                let val = fb.load(ptr, TypeId::I64, 8);
                let sum = fb.add(val, x);
                fb.ret(&[sum]);
                fb.finish();
            }

            let (compiled, obj_bytes) =
                compile_and_write_object(mb.module(), &[is_extern], true);
            let cf = &compiled.functions[0];
            let helper = compiled
                .helper_externs
                .iter()
                .find(|h| h.name == "__tls_get_addr")
                .expect("ELF PIC TLS must declare lazy __tls_get_addr helper extern");

            let seq_pos = cf
                .bytes
                .windows(EXPECTED_GD_SEQ.len())
                .position(|w| w == EXPECTED_GD_SEQ)
                .unwrap_or_else(|| {
                    panic!(
                        "{triple} (extern={is_extern}): missing exact 16-byte TLSGD sequence in {:02X?}",
                        cf.bytes
                    )
                }) as u32;

            let tls_rel = cf
                .relocs
                .iter()
                .find(|r| r.kind == RelocKind::TlsGdX86)
                .expect("missing RelocKind::TlsGdX86");
            assert_eq!(tls_rel.offset, seq_pos + 4);
            assert_eq!(tls_rel.addend, 0);

            let call_rel = cf
                .relocs
                .iter()
                .find(|r| r.kind == RelocKind::CallRel32 && r.symbol.0 == helper.sym.0)
                .expect("missing RelocKind::CallRel32 to __tls_get_addr");
            assert_eq!(call_rel.offset, seq_pos + 12);
            assert_eq!(call_rel.addend, 0);

            // Verify serialized ELF64 relocations (`R_X86_64_TLSGD` & `R_X86_64_PLT32`, addend = -4).
            let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
            let text = parsed.section_by_name(".text").unwrap();
            let mut saw_tlsgd = false;
            let mut saw_plt_call = false;
            for (off, rel) in text.relocations() {
                if let RelocationTarget::Symbol(sid) = rel.target()
                    && let Ok(sym) = parsed.symbol_by_index(sid)
                    && let Ok(name) = sym.name()
                {
                    if name == "dyn_tls_slot"
                        && matches!(
                            rel.flags(),
                            RelocationFlags::Elf {
                                r_type: object::elf::R_X86_64_TLSGD,
                            }
                        )
                    {
                        assert_eq!(off, u64::from(seq_pos + 4));
                        assert_eq!(rel.addend(), -4);
                        saw_tlsgd = true;
                    }
                    if name == "__tls_get_addr"
                        && matches!(
                            rel.flags(),
                            RelocationFlags::Elf {
                                r_type: object::elf::R_X86_64_PLT32,
                            }
                        )
                    {
                        assert_eq!(off, u64::from(seq_pos + 12));
                        assert_eq!(rel.addend(), -4);
                        saw_plt_call = true;
                    }
                }
            }
            assert!(saw_tlsgd, "{triple}: missing ELF R_X86_64_TLSGD");
            assert!(
                saw_plt_call,
                "{triple}: missing ELF R_X86_64_PLT32 to __tls_get_addr"
            );
        }
    }

    // Verify `__tls_get_addr` is lazy: a non-TLS Linux PIC function must NOT emit it.
    {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("no_tls", vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            fb.ret(&[x]);
            fb.finish();
        }
        let (compiled, _) = compile_and_write_object(mb.module(), &[], true);
        assert!(
            !compiled
                .helper_externs
                .iter()
                .any(|h| h.name == "__tls_get_addr"),
            "non-TLS function must not reference __tls_get_addr"
        );
    }
}

// =============================================================================
// 3. Linux & macOS x86-64 Inline Stack Probing (`>= 4096` bytes)
// =============================================================================

#[test]
fn linux_and_macos_inline_stack_probe_for_4k_8k_32k_frames() {
    const SUB_RSP_4096: [u8; 7] = [0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00];
    const PROBE_RSP_QWORD: [u8; 8] = [0x48, 0xC7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x00];
    const MOV_R11_RSP: [u8; 3] = [0x49, 0x89, 0xE3];
    const SUB_R11_32768: [u8; 7] = [0x49, 0x81, 0xEB, 0x00, 0x80, 0x00, 0x00];
    const CMP_RSP_R11: [u8; 3] = [0x4C, 0x39, 0xDC];
    const JNE_BACK_20: [u8; 2] = [0x75, 0xEC];

    let (vc, alloc) = minimal_ret_vcode();
    let mut one_saved = PRegSet::empty();
    one_saved.insert(preg_gpr(Gpr::Rbx)); // 8B push -> (8 + 8 + 4096*k) % 16 == 0!

    for format in [ObjectFormat::Elf, ObjectFormat::MachO] {
        // Exact 4096, 8192 (unrolled) and 32768 (looped) stack allocations.
        for (slot_bytes, expect_unrolled_pages) in [(4096u32, Some(1usize)), (8192, Some(2)), (32768, None)] {
            let slots = [StackSlot {
                size: slot_bytes,
                align: 16,
                addr_taken: false,
                name: None,
                scalable: false,
            }];
            let frame = FrameLayout::compute(
                AbiKind::SysV64,
                &slots,
                &SpillSlotTable::default(),
                one_saved,
                false,
                0,
                false,
                true,
            );
            assert_eq!(frame.stack_alloc, slot_bytes);
            assert!(frame.needs_inline_stack_probe);
            assert!(!frame.needs_chkstk);
            assert!(!frame.uses_red_zone);

            let cfg = EmitConfig {
                format,
                pic: true,
                features: X86_64Features::baseline(),
                patchable_min_prefix: 0,
                chkstk_sym: None,
                returns_wide_avx: false,
                emit_debug: false,
                opt_size: false,
                external_const_pool: false,
            };
            let emitted = emit_function(&vc, &alloc, &frame, &cfg).expect("emit inline probe");
            assert!(
                emitted.relocs.is_empty(),
                "{format:?} {slot_bytes}B: inline stack probe must emit zero relocations"
            );

            let probe_pair: Vec<u8> = SUB_RSP_4096
                .iter()
                .chain(PROBE_RSP_QWORD.iter())
                .copied()
                .collect();
            let pair_count = emitted
                .bytes
                .windows(probe_pair.len())
                .filter(|w| *w == probe_pair.as_slice())
                .count();

            if let Some(pages) = expect_unrolled_pages {
                assert_eq!(
                    pair_count, pages,
                    "{format:?} {slot_bytes}B: expected {pages} unrolled 4096B probes in {:02X?}",
                    emitted.bytes
                );
                assert!(
                    !emitted.bytes.windows(MOV_R11_RSP.len()).any(|w| w == MOV_R11_RSP),
                    "{format:?} {slot_bytes}B: unrolled fast path should not touch r11"
                );
            } else {
                assert_eq!(pair_count, 1, "{format:?} 32768B: expected 1 probe step inside loop");
                assert!(emitted.bytes.windows(MOV_R11_RSP.len()).any(|w| w == MOV_R11_RSP));
                assert!(emitted.bytes.windows(SUB_R11_32768.len()).any(|w| w == SUB_R11_32768));
                assert!(emitted.bytes.windows(CMP_RSP_R11.len()).any(|w| w == CMP_RSP_R11));
                assert!(emitted.bytes.windows(JNE_BACK_20.len()).any(|w| w == JNE_BACK_20));
            }

            // DWARF CFI must reach final CFA offset `8 (ret) + 8 (push rbx) + stack_alloc`.
            match &emitted.unwind {
                UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                    let final_cfa = cfi_ops
                        .iter()
                        .rev()
                        .find_map(|op| match *op {
                            CfiOp::DefCfaOffset(o) => Some(o),
                            _ => None,
                        })
                        .expect("missing DefCfaOffset");
                    assert_eq!(final_cfa, 16 + u64::from(slot_bytes));
                }
                other => panic!("expected DwarfCfi, got {other:?}"),
            }
        }
    }

    // Wide patchable prologue (`patchable_min_prefix = 14`) with 32KB loop must not shift offset 0.
    {
        let slots = [StackSlot {
            size: 32768,
            align: 16,
            addr_taken: false,
            name: None,
            scalable: false,
        }];
        let frame = FrameLayout::compute(
            AbiKind::SysV64,
            &slots,
            &SpillSlotTable::default(),
            PRegSet::empty(),
            false,
            0,
            false,
            true,
        );
        let cfg = EmitConfig {
            format: ObjectFormat::Elf,
            pic: true,
            features: X86_64Features::baseline(),
            patchable_min_prefix: 14,
            chkstk_sym: None,
            returns_wide_avx: false,
            emit_debug: false,
            opt_size: false,
            external_const_pool: false,
        };
        let emitted = emit_function(&vc, &alloc, &frame, &cfg).expect("emit wide patchable probe");
        assert!(emitted.bytes.windows(JNE_BACK_20.len()).any(|w| w == JNE_BACK_20));
        // First instruction must still be `mov r11, rsp` at offset 0 (zero prepended NOPs).
        assert_eq!(&emitted.bytes[..3], &MOV_R11_RSP);
        match &emitted.unwind {
            UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                let final_cfa = cfi_ops
                    .iter()
                    .rev()
                    .find_map(|op| match *op {
                        CfiOp::DefCfaOffset(o) => Some(o),
                        _ => None,
                    })
                    .expect("missing DefCfaOffset");
                assert_eq!(final_cfa, 8 + u64::from(frame.stack_alloc));
            }
            other => panic!("expected DwarfCfi, got {other:?}"),
        }
    }

    // `CallingConv::Naked` must never enable stack probing.
    {
        let slots = [StackSlot {
            size: 8192,
            align: 16,
            addr_taken: false,
            name: None,
            scalable: false,
        }];
        let fl = FrameLayout::compute_with_cc(
            AbiKind::SysV64,
            CallingConv::Naked,
            &slots,
            &SpillSlotTable::default(),
            PRegSet::empty(),
            false,
            0,
            false,
            false,
        );
        assert!(!fl.needs_inline_stack_probe);
        assert!(!fl.needs_chkstk);
    }

    // End-to-end `compile_module` + ELF/Mach-O serialization across 4KB, 8KB, 32KB (and `extern "win64"` on Linux).
    for (triple, cc) in [
        ("x86_64-unknown-linux-gnu", CallingConv::SysV64),
        ("x86_64-unknown-linux-musl", CallingConv::SysV64),
        ("x86_64-apple-darwin", CallingConv::SysV64),
        ("x86_64-unknown-linux-gnu", CallingConv::Win64),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);
        for slot_sz in [4096u32, 8192, 32768] {
            let fid = mb.declare_function(
                format!("probe_{slot_sz}"),
                vec![TypeId::I64],
                vec![TypeId::I64],
                cc,
            );
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let slot = fb.create_slot(slot_sz, 16);
            let base = fb.addr_of_slot(slot);
            let off = fb.const_int(TypeId::I64, u128::from(slot_sz - 8));
            let tail = fb.ptr_offset(base, off);
            let x = fb.param(0);
            fb.store(tail, x, 8);
            let out = fb.load(tail, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        let (compiled, obj_bytes) = compile_and_write_object(mb.module(), &[], true);
        assert!(
            !compiled
                .helper_externs
                .iter()
                .any(|h| h.name == "__chkstk" || h.name == "__rust_probestack"),
            "{triple} ({cc:?}): inline stack probe must not reference __chkstk or __rust_probestack: {:?}",
            compiled.helper_externs
        );
        for cf in &compiled.functions {
            assert!(
                cf.bytes.windows(PROBE_RSP_QWORD.len()).any(|w| w == PROBE_RSP_QWORD),
                "{triple} ({cc:?}): missing inline page touch in {:02X?}",
                cf.bytes
            );
        }
        let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
        assert!(parsed.symbols().all(|s| {
            let n = s.name().unwrap_or("");
            n != "__chkstk" && n != "__rust_probestack" && n != "___chkstk_darwin"
        }));
    }
}

// =============================================================================
// 4. DWARF CFI `SaveXmm128` for `extern "win64"` & `PreserveAll` on ELF / Mach-O
// =============================================================================

#[test]
fn dwarf_cfi_emits_save_xmm128_for_win64_and_preserve_all_on_elf_and_macho() {
    // (a) Direct `build_dwarf_cfi_unwind` CFA offset math check for `SaveXmm128`.
    {
        let events = [
            PrologEvent::PushGpr {
                end_offset: 1,
                reg: Gpr::Rbx,
            },
            PrologEvent::AllocStack {
                end_offset: 5,
                size: 64,
            },
            PrologEvent::SaveXmm128 {
                end_offset: 10,
                xmm: 6,
                stack_offset: 32,
            },
            PrologEvent::SaveXmm128 {
                end_offset: 16,
                xmm: 15,
                stack_offset: 48,
            },
        ];
        match build_dwarf_cfi_unwind(&events) {
            UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                // CFA after push rbx + sub 64 is `rsp + 80`:
                //   [rsp + 32] == CFA - 48, DWARF reg(xmm6) == 23
                //   [rsp + 48] == CFA - 32, DWARF reg(xmm15) == 32
                assert!(cfi_ops.contains(&CfiOp::Offset {
                    reg: dwarf_xmm_reg_x86_64(6),
                    offset: -48,
                }));
                assert!(cfi_ops.contains(&CfiOp::Offset {
                    reg: dwarf_xmm_reg_x86_64(15),
                    offset: -32,
                }));
                assert_eq!(dwarf_xmm_reg_x86_64(0), 17);
                assert_eq!(dwarf_xmm_reg_x86_64(15), 32);
            }
            other => panic!("expected DwarfCfi, got {other:?}"),
        }
    }

    // (b) End-to-end `extern "win64"` & `CallingConv::PreserveAll` on Linux ELF & macOS Mach-O.
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        for cc in [CallingConv::Win64, CallingConv::PreserveAll] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut mb = ModuleBuilder::new(target);
            let sysv_helper = mb.declare_extern(
                "sysv_helper",
                Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64),
            );
            let fid = mb.declare_function(
                "save_xmms_on_unix",
                vec![TypeId::I64, TypeId::F64],
                vec![TypeId::I64],
                cc,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let x = fb.param(0);
                let y = fb.param(1);
                let called = fb
                    .call(sysv_helper, &[x], TypeId::I64, None, None)
                    .expect("helper returns i64");
                let one = fb.const_float_bits(TypeId::F64, u128::from(1.0f64.to_bits()));
                let fy = fb.binop(Opcode::FAdd, InstFlags::NONE, y, one);
                let fbits = fb.cast(Opcode::Bitcast, fy, TypeId::I64);
                let sum = fb.add(called, fbits);
                fb.ret(&[sum]);
                fb.finish();
            }

            let (compiled, obj_bytes) = compile_and_write_object(mb.module(), &[], true);
            let cf = &compiled.functions[0];

            // Compute exact FrameLayout to cross-check every XMM save's CFA offset.
            let m = mb.module();
            let func_syms: Vec<SymRef> =
                (0..m.func_index.len() as u32).map(SymRef).collect();
            let mi = ModuleInfo::new(m, func_syms, vec![], vec![], m.func_index.len() as u32)
                .with_pic(true);
            let lowered = lower_function(&mi, &m.functions[0]).unwrap();
            let mut alloc = AllocOutput::default();
            let env = env_for_func(lowered.abi, cc, lowered.features, lowered.force_fp);
            wz_regalloc::allocate_into(
                &lowered.vcode,
                &env,
                &RegallocOptions {
                    verify: true,
                    ..RegallocOptions::default()
                },
                &mut alloc,
            )
            .unwrap();
            let mut clob = alloc.clobbered_callee_saved;
            let abi_cs = wz_x86_64::regs::callee_saved_reg_set(lowered.abi, cc);
            for op in &lowered.vcode.ops {
                if let wz_regalloc::Operand::CallClobberSet(mask) = *op {
                    clob = clob.union(mask.intersection(abi_cs));
                }
            }
            let scratch_xmm = preg_xmm(wz_x86_64::regs::SCRATCH_VEC_IDX);
            if abi_cs.contains(scratch_xmm) {
                clob.insert(scratch_xmm);
            }
            let frame = FrameLayout::compute_with_cc(
                lowered.abi,
                cc,
                &m.functions[0].slots,
                &alloc.spill_slots,
                clob,
                lowered.has_calls,
                lowered.max_out_stack,
                lowered.force_fp,
                false,
            );
            assert!(
                !frame.saved_xmms.is_empty(),
                "{triple} {cc:?}: expected non-empty saved_xmms"
            );
            let total_cfa_off = 8i64
                + (frame.saved_gprs.len() as i64 + i64::from(frame.uses_fp)) * 8
                + i64::from(frame.stack_alloc);

            match &cf.unwind {
                UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                    for &(xmm, stack_off) in &frame.saved_xmms {
                        let expected_reg = dwarf_xmm_reg_x86_64(xmm);
                        let expected_off = i64::from(stack_off) - total_cfa_off;
                        assert!(
                            expected_off < 0 && expected_off % 16 == 0,
                            "expected negative 16B-aligned CFA offset, got {expected_off}"
                        );
                        assert!(
                            cfi_ops.contains(&CfiOp::Offset {
                                reg: expected_reg,
                                offset: expected_off,
                            }),
                            "{triple} {cc:?}: missing DWARF CFI Offset(reg={expected_reg}, offset={expected_off}) for xmm{xmm} in {cfi_ops:?}"
                        );
                        // Verify matching `movaps [rsp + stack_off], xmm{xmm}` exists in code.
                        let mut exp = Assembler::new();
                        exp.movaps_mr(Mem::base(Gpr::Rsp, stack_off), VecReg::new(xmm))
                            .unwrap();
                        let exp_bytes = exp.finish(target.object_format()).unwrap().bytes;
                        assert!(
                            cf.bytes
                                .windows(exp_bytes.len())
                                .any(|w| w == exp_bytes.as_slice()),
                            "{triple} {cc:?}: missing movaps save for xmm{xmm} at [rsp+{stack_off}]"
                        );
                    }
                }
                other => panic!("{triple} {cc:?}: expected DwarfCfi, got {other:?}"),
            }

            // Serialized object must contain a valid `.eh_frame` / `__eh_frame`.
            let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
            let eh_name = if target.object_format() == ObjectFormat::Elf {
                ".eh_frame"
            } else {
                "__eh_frame"
            };
            let eh = parsed.section_by_name(eh_name).expect("missing eh_frame");
            assert!(!eh.data().unwrap().is_empty());
        }
    }

    // (c) Verify `uses_fp = true` + dynamic 32B stack realignment (`xmm_save_alloc > 0`) on ELF.
    {
        let (vc, alloc) = minimal_ret_vcode();
        let mut clob = PRegSet::empty();
        clob.insert(preg_gpr(Gpr::Rbx));
        clob.insert(preg_xmm(6));
        clob.insert(preg_xmm(7));
        let spills = SpillSlotTable {
            slots: vec![SpillSlotDesc {
                class: RegClass::Vec256,
                size: 32,
                align: 32,
                offset: 0,
                is_scalable: false,
            }],
            frame_size: 32,
            max_align: 32,
            scalable_z_units: 0,
            scalable_p_units: 0,
        };
        let frame = FrameLayout::compute(
            AbiKind::Win64,
            &[],
            &spills,
            clob,
            true,
            0,
            true,
            false,
        );
        assert_eq!(frame.stack_realign, 32);
        assert!(frame.xmm_save_alloc > 0);
        let cfg = EmitConfig {
            format: ObjectFormat::Elf,
            pic: true,
            features: X86_64Features::x86_64_v3(),
            patchable_min_prefix: 0,
            chkstk_sym: None,
            returns_wide_avx: false,
            emit_debug: false,
            opt_size: false,
            external_const_pool: false,
        };
        let emitted = emit_function(&vc, &alloc, &frame, &cfg).expect("emit realigned win64 on ELF");
        // Pre-realignment CFA offset at `SaveXmm128` time: 8 (ret) + 8 (rbp) + 8 (rbx) + xmm_save_alloc.
        let cfa_at_save = 8i64 + 16 + i64::from(frame.xmm_save_alloc);
        match &emitted.unwind {
            UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                for &(xmm, off) in &frame.saved_xmms {
                    let expected = CfiOp::Offset {
                        reg: dwarf_xmm_reg_x86_64(xmm),
                        offset: i64::from(off) - cfa_at_save,
                    };
                    assert!(
                        cfi_ops.contains(&expected),
                        "realigned Win64-on-ELF missing {expected:?} in {cfi_ops:?}"
                    );
                }
            }
            other => panic!("expected DwarfCfi, got {other:?}"),
        }
    }
}
