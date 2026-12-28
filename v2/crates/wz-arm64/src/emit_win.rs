//! Windows ARM64 emission helpers: COFF `dllimport` IAT loads/calls and MSVC SEH
//! `IPtoStateMap` invoke-span emission.

use crate::enc::{A64Inst, AddrMode, Assembler, Gpr, Label, LdStOp, RelocKind, SymRef};
use crate::vcode::CallTgt;

/// Emits a Windows ARM64 `dllimport` IAT pointer load:
/// `adrp rd, __imp_sym; ldr rd, [rd, #:lo12:__imp_sym]`.
pub(crate) fn emit_coff_iat_load(a: &mut Assembler, rd: Gpr, imp_sym: SymRef) {
    a.emit_reloc(A64Inst::Adrp { rd, pages: 0 }, RelocKind::Page21, imp_sym, 0);
    a.emit_reloc(
        A64Inst::LoadStore {
            op: LdStOp::LdrX,
            rt: rd,
            rn: rd,
            mode: AddrMode::Scaled(0),
        },
        RelocKind::PageOff12LdSt8,
        imp_sym,
        0,
    );
}

/// Emits a call instruction (`bl`, `blr`, or COFF IAT `adrp+ldr+blr`) and, when
/// `record_seh_span` is `true`, surrounds the `bl`/`blr` + pinned 4-byte `nop` with
/// `(start_lbl, end_lbl)` labels so `[start + 1, end)` covers both `bl_end - 1` and
/// the return address `bl_end` in `__CxxFrameHandler3`'s `IPtoStateMap`.
pub(crate) fn emit_call_with_optional_seh_span(
    a: &mut Assembler,
    tgt: CallTgt,
    reg_target: Option<Gpr>,
    record_seh_span: bool,
) -> Option<(Label, Label)> {
    if let CallTgt::CoffIat(imp) = tgt {
        emit_coff_iat_load(a, Gpr::IP0, imp);
    }
    if !record_seh_span {
        match tgt {
            CallTgt::Sym(s) => a.bl_sym(s, 0),
            CallTgt::CoffIat(_) => a.emit(A64Inst::Blr { rn: Gpr::IP0 }),
            CallTgt::Reg => a.emit(A64Inst::Blr {
                rn: reg_target.expect("CallTgt::Reg requires register"),
            }),
        }
        return None;
    }
    let start_lbl = a.new_label();
    a.bind(start_lbl);
    match tgt {
        CallTgt::Sym(s) => a.bl_sym(s, 0),
        CallTgt::CoffIat(_) => a.emit(A64Inst::Blr { rn: Gpr::IP0 }),
        CallTgt::Reg => a.emit(A64Inst::Blr {
            rn: reg_target.expect("CallTgt::Reg requires register"),
        }),
    }
    // Pin a 4-byte `nop` immediately after the call so the return address (`bl + 4`)
    // lies strictly inside `(start, end)` and no peephole can elide the padding.
    let was_pinned = a.is_pinned();
    a.set_pin_emits(true);
    a.emit(A64Inst::Nop);
    a.set_pin_emits(was_pinned);
    let end_lbl = a.new_label();
    a.bind(end_lbl);
    Some((start_lbl, end_lbl))
}

/// Emits a sibling tail call (`b sym`, `adrp+ldr x16; br x16`, or `br reg`).
pub(crate) fn emit_tail_call_target(a: &mut Assembler, tgt: CallTgt, reg_target: Option<Gpr>) {
    match tgt {
        CallTgt::Sym(s) => a.b_sym(s, 0),
        CallTgt::CoffIat(imp) => {
            emit_coff_iat_load(a, Gpr::IP0, imp);
            a.emit(A64Inst::Br { rn: Gpr::IP0 });
        }
        CallTgt::Reg => a.emit(A64Inst::Br {
            rn: reg_target.expect("CallTgt::Reg requires register"),
        }),
    }
}

/// Emits an `Invoke` call target and returns its `(start_lbl, end_lbl)` span.
/// When `pad_seh_nop` is `true` (MSVC SEH), appends a pinned 4-byte `nop` inside the span.
pub(crate) fn emit_invoke_target(
    a: &mut Assembler,
    tgt: CallTgt,
    reg_target: Option<Gpr>,
    pad_seh_nop: bool,
) -> (Label, Label) {
    if pad_seh_nop {
        return emit_call_with_optional_seh_span(a, tgt, reg_target, true)
            .expect("record_seh_span returns span");
    }
    match tgt {
        CallTgt::Sym(s) => a.bl_sym_span(s, 0),
        CallTgt::CoffIat(imp) => {
            emit_coff_iat_load(a, Gpr::IP0, imp);
            a.emit_span(A64Inst::Blr { rn: Gpr::IP0 })
        }
        CallTgt::Reg => a.emit_span(A64Inst::Blr {
            rn: reg_target.expect("CallTgt::Reg requires register"),
        }),
    }
}

/// Emits a Darwin Mach-O TLV access (`adrp x0; ldr x0; ldr x8; blr x8`) and returns a
/// [`Label`] bound at `blr x8` for LSDA non-invoke call tracking.
pub(crate) fn emit_darwin_tlv(a: &mut Assembler, sym: SymRef) -> Label {
    let x0 = Gpr::new(0);
    let x8 = Gpr::new(8);
    a.emit_reloc(
        A64Inst::Adrp { rd: x0, pages: 0 },
        RelocKind::TlvpLoadPage21,
        sym,
        0,
    );
    a.emit_reloc(
        A64Inst::LoadStore {
            op: LdStOp::LdrX,
            rt: x0,
            rn: x0,
            mode: AddrMode::Scaled(0),
        },
        RelocKind::TlvpLoadPageOff12,
        sym,
        0,
    );
    a.emit(A64Inst::LoadStore {
        op: LdStOp::LdrX,
        rt: x8,
        rn: x0,
        mode: AddrMode::Scaled(0),
    });
    let call_lbl = a.new_label();
    a.bind(call_lbl);
    a.emit(A64Inst::Blr { rn: x8 });
    call_lbl
}
