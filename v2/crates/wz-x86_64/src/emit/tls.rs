//! Thread-local storage (`MKind::TlsAddr`) machine-code emission across
//! ELF64 (General-Dynamic, Initial-Exec, Local-Exec), Intel macOS Mach-O TLV,
//! and Win64 PE/COFF.

use wz_regalloc::Inst;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::AluOp as EncAluOp;
use crate::enc::regs::{Gpr, GprSize, Mem, Scale, SymRef, SymReloc};
use crate::regs::SCRATCH_GPR_EMIT;
use crate::vcode::TlsModel;

use super::{EmitCtx, gpr_op};

/// Emits a [`crate::vcode::MKind::TlsAddr`] instruction for `model`.
pub(super) fn emit_tls_addr(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    sym: SymRef,
    model: TlsModel,
) -> Result<(), CodegenError> {
    match model {
        TlsModel::ElfGd { tls_get_addr } => {
            // Exact 16-byte ELF64 x86-64 General-Dynamic linker-relaxable sequence;
            // result is returned in `rax` (the fixed def register of this instruction).
            asm.tls_gd_elf64(sym, tls_get_addr);
            Ok(())
        }
        TlsModel::ElfLe => {
            let dst = gpr_op(ctx.alloc, inst, 0)?;
            asm.mov_fs_zero(dst);
            asm.lea_tls_le(dst, sym, 0);
            Ok(())
        }
        TlsModel::ElfIe => {
            let dst = gpr_op(ctx.alloc, inst, 0)?;
            asm.mov_fs_zero(dst);
            asm.alu_rm(
                EncAluOp::Add,
                GprSize::B64,
                dst,
                Mem::rip_sym(sym, SymReloc::TlsIe, 0),
            )?;
            Ok(())
        }
        TlsModel::MachoTlv => {
            // Darwin x86-64 TLV protocol: load descriptor into `rdi`, call through `[rdi]`,
            // result returned in `rax` (which is the fixed def register of this instruction).
            asm.mov_rm(
                GprSize::B64,
                Gpr::Rdi,
                Mem::rip_sym(sym, SymReloc::TlsTlv, 0),
            )?;
            asm.call_mem(Mem::base(Gpr::Rdi, 0))?;
            Ok(())
        }
        TlsModel::CoffWin64 { tls_index } => {
            // Win64 PE/COFF TLS:
            //   mov r11d, dword ptr [rip + _tls_index]  (zero-extends to r11)
            //   mov dst, qword ptr gs:[0x58]            (TEB.ThreadLocalStoragePointer)
            //   mov dst, qword ptr [dst + r11*8]        (module TLS block base)
            //   lea dst, [dst + sym@SECREL32]           (offset within .tls)
            let dst = gpr_op(ctx.alloc, inst, 0)?;
            asm.mov_rm(
                GprSize::B32,
                SCRATCH_GPR_EMIT,
                Mem::rip_sym(tls_index, SymReloc::PcRel, 0),
            )?;
            asm.mov_gs_disp32(dst, 0x58);
            asm.mov_rm(
                GprSize::B64,
                dst,
                Mem::base_index(dst, SCRATCH_GPR_EMIT, Scale::S8, 0),
            )?;
            asm.lea_coff_secrel(dst, sym, 0);
            Ok(())
        }
    }
}
