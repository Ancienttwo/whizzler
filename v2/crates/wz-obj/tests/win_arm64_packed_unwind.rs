//! Tests for Windows ARM64 packed `.pdata` unwind unpacking (`WinArm64UnwindData::Packed`)
//! when emitted into extended `.xdata` alongside an exception handler or MSVC SEH `FuncInfo`.

use object::{Object, ObjectSection};
use wz_obj::{
    DefinedFunction, Linkage, MSVC_EH_MAGIC_NUMBER, MsvcIpToStateEntry, MsvcSehFuncInfo,
    MsvcUnwindMapEntry, ObjSymbolId, ObjectModule, ObjectOptions, SymbolDecl, SymbolKind,
    UnwindRecord, Visibility, WinArm64EpilogScope, WinArm64UnwindData,
    unpack_win_arm64_packed_unwind, write_object,
};
use wz_target::TargetSpec;

/// Constructs a 32-bit Windows ARM64 packed `.pdata` unwind word from its spec fields.
const fn pack_arm64(
    flag: u32,
    func_words: u32,
    reg_f: u32,
    reg_i: u32,
    h: bool,
    cr: u32,
    frame_units_16: u32,
) -> u32 {
    (flag & 0x3)
        | ((func_words & 0x7ff) << 2)
        | ((reg_f & 0x7) << 13)
        | ((reg_i & 0xf) << 16)
        | ((h as u32) << 20)
        | ((cr & 0x3) << 21)
        | ((frame_units_16 & 0x1ff) << 23)
}

#[test]
fn unpack_cr0_unchained_locals_regi_regf_and_homing() {
    // 1. Locals only (32 bytes = 2 * 16): `alloc_s(2)`, `end`.
    let w = pack_arm64(1, 8, 0, 0, false, 0, 2);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w).unwrap();
    assert!(e);
    assert!(scopes.is_empty());
    assert_eq!(codes, vec![0x02, 0xe4]);

    // 2. Large locals (`alloc_m`): 640 bytes = 40 * 16 (`0xC0, 0x28`), `end`.
    let w_big = pack_arm64(1, 16, 0, 0, false, 0, 40);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w_big).unwrap();
    assert!(e);
    assert!(scopes.is_empty());
    assert_eq!(codes, vec![0xc0, 0x28, 0xe4]);

    // 3. RegI = 3 (x19, x20, x21), RegF = 2 (3 FP regs: d8, d9, d10), FrameSize = 64B (sav=48, loc=16).
    // Forward prolog:
    //   save_regp_x(0, 48) -> [0xCC, 0x05]
    //   save_reg(2, 16)    -> [0xD0, 0x82]
    //   save_fregp(0, 24)  -> [0xD8, 0x03]
    //   save_freg(2, 40)   -> [0xDC, 0x85]
    //   alloc_s(1)         -> [0x01]
    // Reversed + end:
    let w_mix = pack_arm64(1, 20, 2, 3, false, 0, 4);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w_mix).unwrap();
    assert!(e);
    assert!(scopes.is_empty());
    assert_eq!(
        codes,
        vec![0x01, 0xdc, 0x85, 0xd8, 0x03, 0xd0, 0x82, 0xcc, 0x05, 0xe4]
    );

    // 4. Homing only (`H = 1`, 64 bytes = `alloc_s(4)`) + 32 bytes locals (`alloc_s(2)`).
    let w_home = pack_arm64(1, 12, 0, 0, true, 0, 6);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w_home).unwrap();
    assert!(e);
    assert!(scopes.is_empty());
    assert_eq!(codes, vec![0x02, 0x04, 0xe4]);
}

#[test]
fn unpack_cr1_unchained_with_lr() {
    // 1. RegI = 0, CR = 1 (lr alone, sav=16, loc=16 -> FrameSize=32):
    // Forward: save_reg_x(11, 16) = [0xD5, 0x61], alloc_s(1) = [0x01].
    let w0 = pack_arm64(1, 10, 0, 0, false, 1, 2);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w0).unwrap();
    assert!(e);
    assert!(scopes.is_empty());
    assert_eq!(codes, vec![0x01, 0xd5, 0x61, 0xe4]);

    // 2. RegI = 1, CR = 1 (x19 + lr, sav=16, loc=0 -> FrameSize=16):
    // Forward: alloc_s(1) = [0x01], save_lrpair(0, 0) = [0xD6, 0x00].
    let w1 = pack_arm64(1, 10, 0, 1, false, 1, 1);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w1).unwrap();
    assert!(e);
    assert!(scopes.is_empty());
    assert_eq!(codes, vec![0xd6, 0x00, 0x01, 0xe4]);

    // 3. RegI = 3 (x19, x20, x21 + lr), RegF = 1 (d8, d9), FrameSize = 80B (sav=48, loc=32):
    // Forward: save_regp_x(0, 48)=[0xCC, 0x05], save_lrpair(1, 16)=[0xD6, 0x42],
    //          save_fregp(0, 32)=[0xD8, 0x04], alloc_s(2)=[0x02].
    let w3 = pack_arm64(1, 16, 1, 3, false, 1, 5);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w3).unwrap();
    assert!(e);
    assert!(scopes.is_empty());
    assert_eq!(codes, vec![0x02, 0xd8, 0x04, 0xd6, 0x42, 0xcc, 0x05, 0xe4]);
}

#[test]
fn unpack_cr2_pac_and_cr3_chained_frames_and_flag2_fragment() {
    // 1. CR = 3, RegI = 2 (x19, x20), H = 1 (64B homing), FrameSize = 128B (sav=80, loc=48):
    // Forward: save_regp_x(0, 80)=[0xCC, 0x09], save_fplr_x(48)=[0x85], set_fp=[0xE1].
    // Epilog shares tail starting at index 1 (skipping `set_fp`).
    let w_cr3 = pack_arm64(1, 24, 0, 2, true, 3, 8);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w_cr3).unwrap();
    assert!(e);
    assert_eq!(
        scopes,
        vec![WinArm64EpilogScope {
            start_offset: 0,
            start_index: 1,
        }]
    );
    assert_eq!(codes, vec![0xe1, 0x85, 0xcc, 0x09, 0xe4]);

    // 2. CR = 2 (PAC `pacibsp`), RegI = 2, FrameSize = 640B (sav=16, loc=624 > 512 -> alloc_m + save_fplr(0)):
    // Forward: pac_sign_lr=[0xFC], save_regp_x(0, 16)=[0xCC, 0x01],
    //          alloc_m(39)=[0xC0, 0x27], save_fplr(0)=[0x40], set_fp=[0xE1].
    let w_cr2 = pack_arm64(1, 32, 0, 2, false, 2, 40);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w_cr2).unwrap();
    assert!(e);
    assert_eq!(
        scopes,
        vec![WinArm64EpilogScope {
            start_offset: 0,
            start_index: 1,
        }]
    );
    assert_eq!(codes, vec![0xe1, 0x40, 0xc0, 0x27, 0xcc, 0x01, 0xfc, 0xe4]);

    // 3. Flag = 2 (fragment without prolog/epilog): E = 0, no epilog scopes, preserves frame unwind codes.
    let w_frag = pack_arm64(2, 12, 0, 2, false, 3, 2);
    let (e, scopes, codes) = unpack_win_arm64_packed_unwind(w_frag).unwrap();
    assert!(!e);
    assert!(scopes.is_empty());
    assert_eq!(codes, vec![0xe1, 0x81, 0xcc, 0x01, 0xe4]);
}

#[test]
fn unpack_rejects_invalid_packed_words() {
    // Flag == 0 (extended .xdata RVA) and Flag == 3 (reserved).
    assert!(unpack_win_arm64_packed_unwind(pack_arm64(0, 4, 0, 0, false, 0, 0)).is_err());
    assert!(unpack_win_arm64_packed_unwind(pack_arm64(3, 4, 0, 0, false, 0, 0)).is_err());
    // RegI > 10.
    assert!(unpack_win_arm64_packed_unwind(pack_arm64(1, 4, 0, 11, false, 0, 16)).is_err());
    // FrameSize too small for CR = 3 (needs >= 16 bytes for <fp, lr>).
    assert!(unpack_win_arm64_packed_unwind(pack_arm64(1, 4, 0, 0, false, 3, 0)).is_err());
    // FrameSize too small for RegI = 4 + CR = 3 (needs >= 32 + 16 = 48 bytes, got 32).
    assert!(unpack_win_arm64_packed_unwind(pack_arm64(1, 4, 0, 4, false, 3, 2)).is_err());
}

#[test]
fn coff_arm64_packed_unwind_with_handler_and_seh_emits_unpacked_xdata_codes() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut module = ObjectModule::new(target);

    module.extern_symbols.push(SymbolDecl {
        id: ObjSymbolId(100),
        name: "__CxxFrameHandler3".to_owned(),
        linkage: Linkage::External,
        visibility: Visibility::Default,
        kind: SymbolKind::Function,
        weak_import: false,
        verbatim_name: false,
    });

    // CR = 2 (PAC), RegI = 2 (x19, x20), RegF = 1 (d8, d9), FrameSize = 64B (sav=32, loc=32).
    // Expected unpacked prolog codes: [set_fp(0xE1), save_fplr_x(32 -> 0x83),
    //   save_fregp(0, 16 -> 0xD8, 0x02), save_regp_x(0, 32 -> 0xCC, 0x03),
    //   pac_sign_lr(0xFC), end(0xE4)] (exact 8 bytes = 2 code words).
    let packed = pack_arm64(1, 8, 1, 2, false, 2, 4);

    module.functions.push(DefinedFunction {
        symbol: SymbolDecl {
            id: ObjSymbolId(1),
            name: "packed_with_seh".to_owned(),
            linkage: Linkage::Global,
            visibility: Visibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        },
        bytes: vec![0u8; 32],
        align: 4,
        relocs: Vec::new(),
        unwind: Some(UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Packed(packed),
            handler: Some(ObjSymbolId(100)),
            seh_func_info: Some(MsvcSehFuncInfo {
                magic_number: MSVC_EH_MAGIC_NUMBER,
                max_state: 1,
                unwind_map: vec![MsvcUnwindMapEntry {
                    to_state: -1,
                    action: None,
                }],
                try_blocks: Vec::new(),
                ip_to_state: vec![MsvcIpToStateEntry {
                    ip_offset: 4,
                    state: 0,
                }],
                disp_unwind_help: 0,
                eh_flags: 1,
            }),
        }),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    let bytes = write_object(&target, &module, &ObjectOptions::default())
        .expect("COFF ARM64 packed+SEH emission must succeed");
    let parsed = object::File::parse(&*bytes).expect("COFF parse");
    let pdata = parsed.section_by_name(".pdata").expect(".pdata section");
    let xdata = parsed.section_by_name(".xdata").expect(".xdata section");
    let pdata_bytes = pdata.data().unwrap();
    let xdata_bytes = xdata.data().unwrap();

    // `.pdata` word 2 must have Flag == 0 (pointing to `.xdata` via relocation, not inline packed).
    assert_eq!(pdata_bytes.len(), 8);
    assert_eq!(u32::from_le_bytes(pdata_bytes[4..8].try_into().unwrap()) & 0x3, 0);

    // Locate the `.xdata` record via `.pdata` word 2 relocation addend (or trailing FuncInfo + record).
    // In `coff.rs`, `emit_msvc_seh_func_info` precedes the `.xdata` header; find the header word
    // whose func_words == 8 (32/4), X == 1, E == 1, epilog_start_index == 1, code_words == 2.
    let expected_hdr: u32 = 8 | (1 << 20) | (1 << 21) | (1 << 22) | (2 << 27);
    let expected_codes: [u8; 8] = [0xe1, 0x83, 0xd8, 0x02, 0xcc, 0x03, 0xfc, 0xe4];
    let mut found = false;
    for off in (0..xdata_bytes.len().saturating_sub(11)).step_by(4) {
        let hdr = u32::from_le_bytes(xdata_bytes[off..off + 4].try_into().unwrap());
        if hdr == expected_hdr && xdata_bytes[off + 4..off + 12] == expected_codes {
            found = true;
            break;
        }
    }
    assert!(
        found,
        "expected unpacked ARM64 .xdata header 0x{expected_hdr:08x} + exact codes {expected_codes:02x?} in .xdata ({xdata_bytes:02x?})"
    );
}
