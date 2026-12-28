//! x86-64 C-variadic prologue, `VaStart`, and TLS emission helpers.

use wz_regalloc::Inst;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::AluOp as EncAluOp;
use crate::enc::regs::{Cc, Gpr, GprSize, Mem, Scale, SymRef, SymReloc, VecReg};
use crate::frame::FrameLayout;
use crate::regs::{SCRATCH_GPR_EMIT, SYSV64_ARG_GPRS, WIN64_ARG_GPRS};
use crate::vcode::{TlsModel, VariadicPrologueInfo};

use super::EmitCtx;
use super::scalar::{def_gpr, use_gpr};

/// Emits the C-variadic register-save prologue immediately after `emit_prologue` (before block 0).
///
/// - **SysV64**: saves `rdi..r9` to `[rsp + reg_save_off + 0..48)`, tests `al` (`test al, al; je`),
///   and conditionally saves `xmm0..xmm7` to `[rsp + reg_save_off + 48..176)`.
/// - **Win64**: homes `rcx/rdx/r8/r9` into the caller's 32-byte shadow space at `[rbp + 16..48)`.
pub(super) fn emit_variadic_prologue(
    asm: &mut Assembler,
    info: VariadicPrologueInfo,
    frame: &FrameLayout,
) -> Result<(), CodegenError> {
    match info {
        VariadicPrologueInfo::SysV64 { fixed_gp, .. } => {
            let base = frame.reg_save_offset.ok_or_else(|| {
                CodegenError::new("wz-x86_64: SysV64 variadic frame missing reg_save_offset".to_owned())
            })?;
            // Save all unused (or all 6) integer arg registers into `[rsp + base + i*8]`.
            for (i, &gpr) in SYSV64_ARG_GPRS.iter().enumerate() {
                if (i as u8) >= fixed_gp {
                    asm.mov_mr(GprSize::B64, Mem::base(Gpr::Rsp, base + (i as i32) * 8), gpr)?;
                }
            }
            // Check `al` (`test al, al; je skip_xmm`) before spilling `xmm0..xmm7`.
            let skip_xmm = asm.create_label();
            asm.test_rr(GprSize::B8, Gpr::Rax, Gpr::Rax)?;
            asm.jcc_label(Cc::E, skip_xmm);
            for i in 0..8u8 {
                asm.movaps_mr(
                    Mem::base(Gpr::Rsp, base + 48 + i32::from(i) * 16),
                    VecReg::new(i),
                )?;
            }
            asm.bind_label(skip_xmm);
            Ok(())
        }
        VariadicPrologueInfo::Win64 { fixed_slots, .. } => {
            // Home anonymous register parameters `rcx/rdx/r8/r9` into caller's 32B shadow space.
            for (i, &gpr) in WIN64_ARG_GPRS.iter().enumerate() {
                if (i as u8) >= fixed_slots {
                    let disp = frame.caller_stack_arg_rbp_offset((i as i32) * 8);
                    asm.mov_mr(GprSize::B64, Mem::base(Gpr::Rbp, disp), gpr)?;
                }
            }
            Ok(())
        }
    }
}

/// Emits `MKind::VaStart` initializing the target `va_list` storage at `ops[0]`.
pub(super) fn emit_va_start(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
) -> Result<(), CodegenError> {
    let ptr = use_gpr(ctx, inst, 0)?;
    let info = ctx.vcode.variadic.ok_or_else(|| {
        CodegenError::new("wz-x86_64: MKind::VaStart without VariadicPrologueInfo".to_owned())
    })?;
    match info {
        VariadicPrologueInfo::SysV64 {
            fixed_gp,
            fixed_xmm,
            fixed_stack_offset,
        } => {
            let reg_save_off = ctx.frame.reg_save_offset.ok_or_else(|| {
                CodegenError::new("wz-x86_64: missing reg_save_offset for SysV64 VaStart".to_owned())
            })?;
            // struct __va_list_tag {
            //   u32 gp_offset;          // +0  = fixed_gp * 8
            //   u32 fp_offset;          // +4  = 48 + fixed_xmm * 16
            //   void *overflow_arg_area;// +8  = rbp + caller_stack_arg_rbp_offset(fixed_stack_offset)
            //   void *reg_save_area;    // +16 = rsp + reg_save_off
            // }
            let gp_off = i32::from(fixed_gp) * 8;
            let fp_off = 48 + i32::from(fixed_xmm) * 16;
            let ovf_disp = ctx
                .frame
                .caller_stack_arg_rbp_offset(fixed_stack_offset as i32);

            asm.mov_mi(GprSize::B32, Mem::base(ptr, 0), gp_off)?;
            asm.mov_mi(GprSize::B32, Mem::base(ptr, 4), fp_off)?;
            asm.lea(GprSize::B64, SCRATCH_GPR_EMIT, Mem::base(Gpr::Rbp, ovf_disp))?;
            asm.mov_mr(GprSize::B64, Mem::base(ptr, 8), SCRATCH_GPR_EMIT)?;
            asm.lea(
                GprSize::B64,
                SCRATCH_GPR_EMIT,
                Mem::base(Gpr::Rsp, reg_save_off),
            )?;
            asm.mov_mr(GprSize::B64, Mem::base(ptr, 16), SCRATCH_GPR_EMIT)?;
            Ok(())
        }
        VariadicPrologueInfo::Win64 {
            fixed_slots,
            fixed_stack_offset,
        } => {
            // Win64 `va_list` is a `char*` pointing to the first anonymous 8-byte slot
            // (in the homed shadow space for slots 0..3, or directly on the stack >= 32).
            let first_va_disp = if fixed_slots < 4 {
                i32::from(fixed_slots) * 8
            } else {
                fixed_stack_offset as i32
            };
            let disp = ctx.frame.caller_stack_arg_rbp_offset(first_va_disp);
            asm.lea(GprSize::B64, SCRATCH_GPR_EMIT, Mem::base(Gpr::Rbp, disp))?;
            asm.mov_mr(GprSize::B64, Mem::base(ptr, 0), SCRATCH_GPR_EMIT)?;
            Ok(())
        }
    }
}

/// Emits `MKind::TlsAddr` across ELF64 (GD/LE/IE), Mach-O TLV, and Win64 COFF.
pub(super) fn emit_tls_addr(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    sym: SymRef,
    model: TlsModel,
) -> Result<(), CodegenError> {
    match model {
        TlsModel::ElfGd { tls_get_addr } => {
            // 16-byte linker-relaxable ELF64 General-Dynamic sequence (returns address in `rax`).
            asm.tls_gd_x86(sym, tls_get_addr);
            Ok(())
        }
        TlsModel::ElfLe => {
            let dst = def_gpr(ctx, inst, 0)?;
            asm.mov_fs_zero(dst);
            asm.lea_tls_le(dst, sym, 0);
            Ok(())
        }
        TlsModel::ElfIe => {
            let dst = def_gpr(ctx, inst, 0)?;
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
            asm.mov_rm(
                GprSize::B64,
                Gpr::Rdi,
                Mem::rip_sym(sym, SymReloc::TlsTlv, 0),
            )?;
            asm.call_mem(Mem::base(Gpr::Rdi, 0))?;
            Ok(())
        }
        TlsModel::CoffWin64 { tls_index } => {
            let dst = def_gpr(ctx, inst, 0)?;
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
