//! Global-address PIC/GOT selection and Thread-Local Storage (`TlsAddr`)
//! instruction selection for `wz-x86_64`.

use rustc_hash::FxHashMap;
use wz_ir::{DataId, DataSection, FuncEntry, FuncId, Inst, InstFlags, Linkage, Visibility};
use wz_regalloc::{Operand, RegClass, RematKind, VReg};
use wz_target::{CallingConv, ObjectFormat, Os};

use crate::CodegenError;
use crate::enc::regs::{Gpr, SymRef, SymReloc};
use crate::regs::{call_clobbers, preg_gpr};
use crate::vcode::{MKind, TlsModel, def_any, def_fixed};

use super::{LowerCtx, ModuleInfo};

impl ModuleInfo<'_> {
    /// Attaches PE/COFF `dllimport` IAT symbol mappings (`FuncId`/`DataId` -> `__imp_<name>`).
    pub fn with_dllimport(
        mut self,
        func_imp_syms: FxHashMap<FuncId, SymRef>,
        data_imp_syms: FxHashMap<DataId, SymRef>,
    ) -> Self {
        self.dllimport_func_syms = func_imp_syms;
        self.dllimport_data_syms = data_imp_syms;
        self
    }

    /// Returns the COFF `__imp_<name>` IAT symbol for `id` when targeting PE/COFF and `id` is `dllimport`.
    #[inline]
    pub(crate) fn dllimport_func_sym(&self, id: FuncId) -> Option<SymRef> {
        if self.module.target.object_format() == ObjectFormat::Coff {
            self.dllimport_func_syms.get(&id).copied()
        } else {
            None
        }
    }

    /// Returns the COFF `__imp_<name>` IAT symbol for `id` when targeting PE/COFF and `id` is `dllimport`.
    #[inline]
    pub(crate) fn dllimport_data_sym(&self, id: DataId) -> Option<SymRef> {
        if self.module.target.object_format() == ObjectFormat::Coff {
            self.dllimport_data_syms.get(&id).copied()
        } else {
            None
        }
    }
}

/// Loads a COFF `dllimport` pointer from its IAT slot (`mov dst, qword ptr [rip + __imp_<name>]`).
pub(super) fn emit_load_dllimport_ptr(ctx: &mut LowerCtx<'_>, imp_sym: SymRef) -> VReg {
    let ptr = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::LeaSym {
            sym: imp_sym,
            reloc: SymReloc::GotPcRel,
            addend: 0,
        },
        &[def_any(ptr)],
    );
    ptr
}

/// Returns `true` when a locally defined symbol with `(linkage, visibility)` is
/// interposable under non-Windows PIC and must be addressed through the GOT
/// (`R_X86_64_REX_GOTPCRELX` / `X86_64_RELOC_GOT_LOAD`, which linkers relax back
/// to direct `lea` for non-preemptible symbols in PIE/executables).
#[inline]
const fn is_pic_interposable(linkage: Linkage, visibility: Visibility) -> bool {
    !matches!(linkage, Linkage::Internal | Linkage::Private)
        && !matches!(visibility, Visibility::Hidden)
}

/// Returns `true` when `inst` is an `Opcode::AddrOfGlobal` targeting a TLS object
/// (`DataSection::Tls`), whose lowering (`ElfGd`, `ElfIe`, `MachoTlv`) may clobber `EFLAGS`.
pub(super) fn is_tls_addr_of_global(ctx: &LowerCtx<'_>, inst: Inst) -> bool {
    if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
        return false;
    }
    let Some(&raw_id) = ctx.func.inst_raw_operands(&inst).first() else {
        return false;
    };
    let did = DataId::new(raw_id);
    ctx.mi
        .module
        .data_objects
        .get(did.index())
        .is_some_and(|d| d.section == DataSection::Tls)
}

/// Computes `(SymRef, SymReloc)` for non-TLS `Opcode::AddrOfGlobal`.
pub(super) fn global_sym_and_reloc(
    mi: &ModuleInfo<'_>,
    raw_id: u32,
    is_func: bool,
) -> Result<(SymRef, SymReloc), CodegenError> {
    let os = mi.module.target.os;
    if is_func {
        let fid = FuncId::new(raw_id);
        if let Some(imp_sym) = mi.dllimport_func_sym(fid) {
            return Ok((imp_sym, SymReloc::GotPcRel));
        }
        let sym = mi.func_sym(fid)?;
        let use_got = if mi.pic && os != Os::Windows {
            match mi.module.func_index.get(fid.index()) {
                Some(FuncEntry::Extern(_)) => true,
                Some(FuncEntry::Defined(fi)) => mi
                    .module
                    .functions
                    .get(*fi as usize)
                    .is_none_or(|f| is_pic_interposable(f.meta.linkage, f.meta.visibility)),
                None => true,
            }
        } else {
            false
        };
        let reloc = if use_got {
            SymReloc::GotPcRel
        } else {
            SymReloc::PcRel
        };
        Ok((sym, reloc))
    } else {
        let did = DataId::new(raw_id);
        if let Some(imp_sym) = mi.dllimport_data_sym(did) {
            return Ok((imp_sym, SymReloc::GotPcRel));
        }
        let (sym, is_ext) = mi.data_sym(did)?;
        let use_got = if os == Os::Windows {
            false
        } else if is_ext {
            true
        } else if mi.pic {
            mi.module
                .data_objects
                .get(did.index())
                .is_some_and(|d| is_pic_interposable(d.linkage, d.visibility))
        } else {
            false
        };
        let reloc = if use_got {
            SymReloc::GotPcRel
        } else {
            SymReloc::PcRel
        };
        Ok((sym, reloc))
    }
}

/// Lowers `Opcode::AddrOfGlobal` for both TLS variables (`ElfGd`/`ElfLe`/`ElfIe`,
/// `MachoTlv`, `CoffWin64`) and ordinary function/data globals (`LeaSym` via direct
/// RIP-relative `lea` or PIC GOT load).
pub(super) fn lower_addr_of_global(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let raw_id = ctx.func.inst_raw_operands(&inst)[0];
    let is_func = inst.flags.contains(InstFlags::GLOBAL_IS_FUNC);
    if !is_func {
        let did = DataId::new(raw_id);
        if let Some(dobj) = ctx.mi.module.data_objects.get(did.index())
            && dobj.section == DataSection::Tls
        {
            let (sym, is_ext) = ctx.mi.data_sym(did)?;
            let dst = ctx.val_reg(inst.result)?;
            match ctx.mi.module.target.object_format() {
                ObjectFormat::Elf => {
                    if ctx.mi.pic || ctx.mi.tls_dynamic {
                        // ELF64 General-Dynamic (`R_X86_64_TLSGD` + `call __tls_get_addr@PLT`):
                        // safe in `-shared` `.so` / `cdylib` / `proc-macro` / `dlopen()` and
                        // automatically relaxed to LE/IE by GNU ld / lld in executables/PIEs.
                        ctx.flush_carry_before_clobber();
                        ctx.has_calls = true;
                        if ctx.vcode.uses_wide_avx {
                            ctx.vcode.push_inst(MKind::Vzeroupper, &[]);
                        }
                        let tls_get_addr = ctx.mi.tls_get_addr_sym();
                        let clobbers = call_clobbers(CallingConv::SysV64, ctx.features);
                        ctx.vcode.push_inst(
                            MKind::TlsAddr {
                                sym,
                                model: TlsModel::ElfGd { tls_get_addr },
                            },
                            &[
                                def_fixed(dst, preg_gpr(Gpr::Rax)),
                                Operand::CallClobberSet(clobbers),
                            ],
                        );
                    } else if !is_ext {
                        ctx.vcode.push_inst(
                            MKind::TlsAddr {
                                sym,
                                model: TlsModel::ElfLe,
                            },
                            &[def_any(dst)],
                        );
                    } else {
                        ctx.flush_carry_before_clobber();
                        ctx.vcode.push_inst(
                            MKind::TlsAddr {
                                sym,
                                model: TlsModel::ElfIe,
                            },
                            &[def_any(dst)],
                        );
                    }
                    return Ok(());
                }
                ObjectFormat::MachO => {
                    ctx.flush_carry_before_clobber();
                    ctx.has_calls = true;
                    if ctx.vcode.uses_wide_avx {
                        ctx.vcode.push_inst(MKind::Vzeroupper, &[]);
                    }
                    let clobbers = call_clobbers(CallingConv::SysV64, ctx.features);
                    ctx.vcode.push_inst(
                        MKind::TlsAddr {
                            sym,
                            model: TlsModel::MachoTlv,
                        },
                        &[
                            def_fixed(dst, preg_gpr(Gpr::Rax)),
                            Operand::CallClobberSet(clobbers),
                        ],
                    );
                    return Ok(());
                }
                ObjectFormat::Coff => {
                    let tls_index = ctx.mi.tls_index_sym();
                    ctx.vcode.push_inst(
                        MKind::TlsAddr {
                            sym,
                            model: TlsModel::CoffWin64 { tls_index },
                        },
                        &[def_any(dst)],
                    );
                    return Ok(());
                }
                ObjectFormat::Wasm => {
                    return Err(CodegenError::new(
                        "wz-x86_64: unsupported Wasm object format for TLS".to_owned(),
                    ));
                }
            }
        }
    }
    let (sym, reloc) = global_sym_and_reloc(ctx.mi, raw_id, is_func)?;
    let dst = ctx.val_reg(inst.result)?;
    ctx.vcode.push_inst(
        MKind::LeaSym {
            sym,
            reloc,
            addend: 0,
        },
        &[def_any(dst)],
    );
    let remat_idx = ctx.vcode.remat_tables.syms.len() as u32;
    ctx.vcode.remat_tables.syms.push((sym, reloc, 0));
    ctx.vcode.set_remat(dst, RematKind::GlobalAddr(remat_idx));
    Ok(())
}
