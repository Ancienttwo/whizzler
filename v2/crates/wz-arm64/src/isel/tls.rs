//! Thread-local storage lowering for Mach-O TLV and Linux ELF64 (`LE`, `IE`, `TLSDESC`).

use wz_regalloc::VReg;
use wz_target::ObjectFormat;

use crate::CodegenError;
use crate::enc::SymRef;
use crate::vcode::{MKind, OpList, def_fixed};

use super::{HelperId, Lower};

/// Linux ELF64 AArch64 thread-local storage access model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ElfTlsModel {
    /// Selects General-Dynamic (`TLSDESC`) when `pic`, Initial-Exec for `!pic && is_extern`,
    /// and Local-Exec for `!pic && !is_extern`.
    #[default]
    Auto,
    /// Local-Exec (`R_AARCH64_TLSLE_ADD_TPREL_HI12` / `LO12_NC`).
    LocalExec,
    /// Initial-Exec (`R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21` / `LD64_GOTTPREL_LO12_NC`).
    InitialExec,
    /// General-Dynamic via AArch64 `TLSDESC` (`R_AARCH64_TLSDESC_*`), required for
    /// `dlopen`-loaded shared objects (`cdylib`, `dylib`, `proc-macro`).
    GeneralDynamic,
}

impl Lower<'_> {
    pub(super) fn lower_tls_addr(&mut self, data_idx: usize, sym: SymRef) -> Result<VReg, CodegenError> {
        match self.mi.m.target.object_format() {
            ObjectFormat::MachO => {
                let x0 = self.new_g();
                let mut o = OpList::default();
                o.raw(def_fixed(x0, crate::regs::px(0)));
                o.clobbers = Some(crate::regs::tlv_clobbers());
                self.emit(MKind::Tlv { sym }, o);
                let r = self.new_g();
                self.mov(r, x0);
                Ok(r)
            }
            ObjectFormat::Elf => {
                let r = self.new_g();
                let mut o = OpList::default();
                o.dg(r);
                let is_extern = self.mi.data_is_extern(data_idx);
                let model = match self.mi.tls_model {
                    ElfTlsModel::Auto => {
                        if self.mi.pic {
                            ElfTlsModel::GeneralDynamic
                        } else if is_extern {
                            ElfTlsModel::InitialExec
                        } else {
                            ElfTlsModel::LocalExec
                        }
                    }
                    explicit => explicit,
                };
                match model {
                    ElfTlsModel::LocalExec => {
                        self.emit(MKind::TlsElfLe { sym }, o);
                    }
                    ElfTlsModel::InitialExec => {
                        self.emit(MKind::TlsElfIe { sym }, o);
                    }
                    ElfTlsModel::GeneralDynamic => {
                        o.clobbers = Some(crate::regs::tlsdesc_clobbers());
                        self.emit(MKind::TlsElfGd { sym }, o);
                    }
                    ElfTlsModel::Auto => unreachable!(),
                }
                Ok(r)
            }
            ObjectFormat::Coff => {
                let tls_index = self.mi.helper(HelperId::TlsIndex);
                let r = self.new_g();
                let mut o = OpList::default();
                o.dg(r);
                self.emit(MKind::TlsWinArm64 { sym, tls_index }, o);
                Ok(r)
            }
            ObjectFormat::Wasm => Err(CodegenError::unsupported("Wasm TLS in wz-arm64")),
        }
    }
}
