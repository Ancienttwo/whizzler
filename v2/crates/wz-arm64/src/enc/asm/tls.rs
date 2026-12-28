//! Thread-local storage instruction sequences for Mach-O TLV and Linux ELF64
//! (`Local-Exec`, `Initial-Exec`, and `General-Dynamic` `TLSDESC`).

use crate::enc::SysReg;

use super::{
    A64Inst, AddSubOp, AddrMode, Assembler, Gpr, Item, Label, LdStOp, RegExtend, RelocKind, Size,
    SymRef, encode,
};

impl Assembler {
    /// Darwin thread-local variable access: leaves the address of `sym` in
    /// `x0` (`adrp x0, sym@TLVPPAGE; ldr x0, [x0, sym@TLVPPAGEOFF];
    /// ldr x8, [x0]; blr x8`). Clobbers `x0`, `x8`, `x16`, `x17`, `x30`, NZCV.
    pub fn tlv_addr(&mut self, sym: SymRef) {
        let x0 = Gpr::new(0);
        let x8 = Gpr::new(8);
        self.emit_reloc(
            A64Inst::Adrp { rd: x0, pages: 0 },
            RelocKind::TlvpLoadPage21,
            sym,
            0,
        );
        self.emit_reloc(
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
        self.emit(A64Inst::LoadStore {
            op: LdStOp::LdrX,
            rt: x8,
            rn: x0,
            mode: AddrMode::Scaled(0),
        });
        self.emit(A64Inst::Blr { rn: x8 });
    }

    /// Linux ELF64 Local-Exec TLS access:
    /// `mrs rd, tpidr_el0; add rd, rd, :tprel_hi12:sym, lsl #12; add rd, rd, :tprel_lo12_nc:sym`.
    pub fn tls_elf_le(&mut self, rd: Gpr, sym: SymRef) {
        self.emit(A64Inst::Mrs {
            rt: rd,
            reg: SysReg::TpidrEl0,
        });
        self.emit_reloc(
            A64Inst::AddSubImm {
                op: AddSubOp::Add,
                size: Size::X,
                rd,
                rn: rd,
                imm12: 0,
                lsl12: true,
            },
            RelocKind::TlsLeHi12,
            sym,
            0,
        );
        self.emit_reloc(
            A64Inst::add_imm(AddSubOp::Add, Size::X, rd, rd, 0),
            RelocKind::TlsLeLo12,
            sym,
            0,
        );
    }

    /// Linux ELF64 Initial-Exec TLS access:
    /// `mrs rd, tpidr_el0; adrp tmp, :gottprel:sym; ldr tmp, [tmp, :gottprel_lo12:sym]; add rd, rd, tmp`.
    pub fn tls_elf_ie(&mut self, rd: Gpr, tmp: Gpr, sym: SymRef) {
        self.emit(A64Inst::Mrs {
            rt: rd,
            reg: SysReg::TpidrEl0,
        });
        self.emit_reloc(
            A64Inst::Adrp { rd: tmp, pages: 0 },
            RelocKind::TlsIePage21,
            sym,
            0,
        );
        self.emit_reloc(
            A64Inst::LoadStore {
                op: LdStOp::LdrX,
                rt: tmp,
                rn: tmp,
                mode: AddrMode::Scaled(0),
            },
            RelocKind::TlsIePageOff12,
            sym,
            0,
        );
        self.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, rd, rd, tmp));
    }

    /// Linux ELF64 General-Dynamic (`TLSDESC`) TLS access:
    ///
    /// ```text
    /// adrp x0, :tlsdesc:sym             // R_AARCH64_TLSDESC_ADR_PAGE21
    /// ldr  x1, [x0, #:tlsdesc_lo12:sym] // R_AARCH64_TLSDESC_LD64_LO12
    /// add  x0, x0, #:tlsdesc_lo12:sym   // R_AARCH64_TLSDESC_ADD_LO12
    /// .tlsdesccall sym
    /// blr  x1                           // R_AARCH64_TLSDESC_CALL
    /// mrs  x1, tpidr_el0
    /// add  rd, x1, x0
    /// ```
    ///
    /// Clobbers `x0`, `x1`, `x30` (`lr`), and `NZCV`; preserves `x2..=x29` and
    /// `v0..=v31`. Pushes the entire 6-instruction group before checking literal
    /// pool distance so no pool island can split the TLSDESC sequence. Returns a
    /// [`Label`] bound at `blr x1` for LSDA non-invoke call tracking.
    pub fn tls_elf_gd(&mut self, rd: Gpr, sym: SymRef) -> Label {
        let x0 = Gpr::new(0);
        let x1 = Gpr::new(1);
        self.push(
            Item::Reloc {
                word: encode(&A64Inst::Adrp { rd: x0, pages: 0 }),
                kind: RelocKind::TlsGdPage21,
                sym,
                addend: 0,
            },
            4,
        );
        self.push(
            Item::Reloc {
                word: encode(&A64Inst::LoadStore {
                    op: LdStOp::LdrX,
                    rt: x1,
                    rn: x0,
                    mode: AddrMode::Scaled(0),
                }),
                kind: RelocKind::TlsGdPageOff12,
                sym,
                addend: 0,
            },
            4,
        );
        self.push(
            Item::Reloc {
                word: encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 0)),
                kind: RelocKind::TlsGdAddLo12,
                sym,
                addend: 0,
            },
            4,
        );
        let call_lbl = self.new_label();
        self.bind(call_lbl);
        self.push(
            Item::Reloc {
                word: encode(&A64Inst::Blr { rn: x1 }),
                kind: RelocKind::TlsGdCall,
                sym,
                addend: 0,
            },
            4,
        );
        let mrs_word = encode(&A64Inst::Mrs {
            rt: x1,
            reg: SysReg::TpidrEl0,
        });
        let add_word = encode(&A64Inst::add_reg(AddSubOp::Add, Size::X, rd, x1, x0));
        if self.is_pinned() {
            self.push(Item::PinnedWord(mrs_word), 4);
            self.push(Item::PinnedWord(add_word), 4);
        } else {
            self.push(Item::Word(mrs_word), 4);
            self.push(Item::Word(add_word), 4);
        }
        self.check_pool_hard();
        call_lbl
    }

    /// Alias for [`Self::tls_elf_gd`] that discards the returned call-site label.
    pub fn tls_elf_desc(&mut self, rd: Gpr, sym: SymRef) {
        let _ = self.tls_elf_gd(rd, sym);
    }

    /// Windows ARM64 implicit TLS access via `x18` TEB (`ThreadLocalStoragePointer` at `TEB + 0x58`):
    ///
    /// ```text
    /// adrp tmp, _tls_index
    /// ldr  wTmp, [tmp, #:lo12:_tls_index]
    /// ldr  rd, [x18, #0x58]
    /// ldr  rd, [rd, tmp, lsl #3]
    /// add  rd, rd, #:secrel_hi12:sym, lsl #12
    /// add  rd, rd, #:secrel_lo12:sym
    /// ```
    ///
    /// `tmp` must differ from `rd` and `x18` (e.g., `X17`).
    pub fn tls_win_arm64(&mut self, rd: Gpr, tmp: Gpr, tls_index: SymRef, sym: SymRef) {
        self.emit_reloc(
            A64Inst::Adrp { rd: tmp, pages: 0 },
            RelocKind::Page21,
            tls_index,
            0,
        );
        self.emit_reloc(
            A64Inst::LoadStore {
                op: LdStOp::LdrW,
                rt: tmp,
                rn: tmp,
                mode: AddrMode::Scaled(0),
            },
            RelocKind::PageOff12LdSt4,
            tls_index,
            0,
        );
        self.emit(A64Inst::LoadStore {
            op: LdStOp::LdrX,
            rt: rd,
            rn: Gpr::new(18),
            mode: AddrMode::Scaled(0x58),
        });
        self.emit(A64Inst::LoadStore {
            op: LdStOp::LdrX,
            rt: rd,
            rn: rd,
            mode: AddrMode::Reg {
                rm: tmp,
                extend: RegExtend::Lsl,
                shifted: true,
            },
        });
        self.emit_reloc(
            A64Inst::AddSubImm {
                op: AddSubOp::Add,
                size: Size::X,
                rd,
                rn: rd,
                imm12: 0,
                lsl12: true,
            },
            RelocKind::CoffSecRelHigh12A,
            sym,
            0,
        );
        self.emit_reloc(
            A64Inst::add_imm(AddSubOp::Add, Size::X, rd, rd, 0),
            RelocKind::CoffSecRelLow12A,
            sym,
            0,
        );
    }
}
