//! AArch64 thread-local storage instruction sequences for ELF64 (LE, IE, TLSDESC)
//! and Windows ARM64 PE/COFF (`x18` TEB + `_tls_index` + `SECREL_HIGH12A`/`LOW12A`).

use super::Assembler;
use super::super::inst::{A64Inst, AddSubOp, AddrMode, LdStOp, RegExtend, SysReg};
use super::super::regs::{Gpr, Size};
use super::super::reloc::{RelocKind, SymRef};

impl Assembler {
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

    /// Linux ELF64 General-Dynamic TLSDESC access (exact 4-reloc sequence with `addend == 0`
    /// on `R_AARCH64_TLSDESC_CALL`, clobbers `x0`, `x1`, `x30`, flags; returns address in `rd`):
    ///
    /// ```text
    /// adrp x0, :tlsdesc:sym             // R_AARCH64_TLSDESC_ADR_PAGE21
    /// ldr  x1, [x0, :tlsdesc_lo12:sym]  // R_AARCH64_TLSDESC_LD64_LO12
    /// add  x0, x0, :tlsdesc_lo12:sym    // R_AARCH64_TLSDESC_ADD_LO12
    /// blr  x1                           // R_AARCH64_TLSDESC_CALL (addend = 0)
    /// mrs  rd, tpidr_el0
    /// add  rd, rd, x0
    /// ```
    pub fn tls_elf_desc(&mut self, rd: Gpr, sym: SymRef) {
        let x0 = Gpr::new(0);
        let x1 = Gpr::new(1);
        self.emit_reloc(
            A64Inst::Adrp { rd: x0, pages: 0 },
            RelocKind::TlsGdPage21,
            sym,
            0,
        );
        self.emit_reloc(
            A64Inst::LoadStore {
                op: LdStOp::LdrX,
                rt: x1,
                rn: x0,
                mode: AddrMode::Scaled(0),
            },
            RelocKind::TlsGdPageOff12,
            sym,
            0,
        );
        self.emit_reloc(
            A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 0),
            RelocKind::TlsGdAddLo12,
            sym,
            0,
        );
        self.emit_reloc(A64Inst::Blr { rn: x1 }, RelocKind::TlsGdCall, sym, 0);
        self.emit(A64Inst::Mrs {
            rt: rd,
            reg: SysReg::TpidrEl0,
        });
        self.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, rd, rd, x0));
    }

    /// Windows ARM64 PE/COFF TLS access (`x18` TEB + `_tls_index` + `SECREL_HIGH12A`/`LOW12A`):
    ///
    /// ```text
    /// adrp x17, _tls_index
    /// ldr  w17, [x17, #:lo12:_tls_index]
    /// ldr  rd, [x18, #0x58]
    /// ldr  rd, [rd, x17, lsl #3]
    /// add  rd, rd, :secrel_hi12:sym, lsl #12
    /// add  rd, rd, :secrel_lo12:sym
    /// ```
    pub fn tls_win_arm64(&mut self, rd: Gpr, sym: SymRef, tls_index: SymRef) {
        let x17 = Gpr::new(17);
        let x18 = Gpr::new(18);
        self.emit_reloc(
            A64Inst::Adrp { rd: x17, pages: 0 },
            RelocKind::Page21,
            tls_index,
            0,
        );
        self.emit_reloc(
            A64Inst::LoadStore {
                op: LdStOp::LdrW,
                rt: x17,
                rn: x17,
                mode: AddrMode::Scaled(0),
            },
            RelocKind::PageOff12LdSt4,
            tls_index,
            0,
        );
        self.emit(A64Inst::LoadStore {
            op: LdStOp::LdrX,
            rt: rd,
            rn: x18,
            mode: AddrMode::Scaled(0x58),
        });
        self.emit(A64Inst::LoadStore {
            op: LdStOp::LdrX,
            rt: rd,
            rn: rd,
            mode: AddrMode::Reg {
                rm: x17,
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
