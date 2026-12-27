//! Dynamic-length inline `memcpy` emission (`0..=128` bytes inline via NEON `ldp`/`stp`,
//! falling back to libc `memcpy` for `len > 128`) and frameless `__wz_copy_dyn_32` stub.

use wz_obj::{UNWIND_ARM64_MODE_FRAMELESS, UnwindRecord, WinArm64UnwindData};
use wz_target::ObjectFormat;

use crate::enc::{
    A64Inst, AddSubOp, AddrMode, Assembler, Cond, FpMemSize, Gpr, Label, LdStOp, PairMode,
    RegExtend, Size, SymRef, VReg,
};
use crate::{CodegenError, OutlinedFunction};

const X16: Gpr = Gpr::IP0;
const X17: Gpr = Gpr::IP1;

/// Emits a fast dynamic-length `memcpy(dst, src, len)` inline:
/// - `0`: immediate exit
/// - `1..=3`: branchless 3-byte overlapping copy
/// - `4..=7`, `8..=15`, `16..=32`: two overlapping loads before two stores
/// - `33..=64`: two overlapping 32-byte NEON `ldp q`/`stp q` pairs (`q0..q3`)
/// - `65..=128`: four overlapping 32-byte NEON `ldp q`/`stp q` pairs (`q0..q7`)
/// - `> 128`: call or tail-branch to libc `memcpy`
///
/// Relies on AAPCS64 caller-saved volatile registers `x3..x5`, `x16..x17`, `q0..q7`.
pub(crate) fn emit_copy_dyn_32_body(
    a: &mut Assembler,
    dst: Gpr,
    src: Gpr,
    len: Gpr,
    sym: SymRef,
    tail_branch: bool,
    non_invoke_call_labels: Option<&mut Vec<Label>>,
) {
    let q0 = VReg::new(0);
    let q1 = VReg::new(1);
    let q2 = VReg::new(2);
    let q3 = VReg::new(3);
    let q4 = VReg::new(4);
    let q5 = VReg::new(5);
    let q6 = VReg::new(6);
    let q7 = VReg::new(7);
    let t3 = Gpr::new(3);
    let t4 = Gpr::new(4);
    let t5 = Gpr::new(5);

    let done = a.new_label();
    let gt32 = a.new_label();
    let gt64 = a.new_label();
    let slow = a.new_label();
    let ge8 = a.new_label();
    let ge4 = a.new_label();
    let ge16 = a.new_label();

    // Binary split at 8B: 1..=3B falls straight through with 0 taken branches and skips `cmp #32`;
    // 4..=7B and 8..=15B take 1 branch and skip `cmp #32`; 16..=32B and >32B check `#32` under `ge16`.
    a.cbz(Size::X, len, done);
    a.emit(A64Inst::cmp_imm(Size::X, len, 8));
    a.b_cond(Cond::Hs, ge8);
    a.emit(A64Inst::cmp_imm(Size::X, len, 4));
    a.b_cond(Cond::Hs, ge4);

    // 1..=3 bytes: branchless 3-byte overlapping copy (offsets 0, len>>1, len-1).
    a.emit(A64Inst::ldst(LdStOp::Ldrb, t3, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::lsr_imm(Size::X, X16, len, 1));
    a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, X17, len, 1));
    a.emit(A64Inst::ldst(
        LdStOp::Ldrb,
        t4,
        src,
        AddrMode::Reg {
            rm: X16,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(
        LdStOp::Ldrb,
        t5,
        src,
        AddrMode::Reg {
            rm: X17,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(LdStOp::Strb, t3, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::ldst(
        LdStOp::Strb,
        t4,
        dst,
        AddrMode::Reg {
            rm: X16,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(
        LdStOp::Strb,
        t5,
        dst,
        AddrMode::Reg {
            rm: X17,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 4..=7 bytes: two overlapping 4B loads before two 4B stores.
    a.bind(ge4);
    a.emit(A64Inst::ldst(LdStOp::LdrW, X16, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, src, len));
    a.emit(A64Inst::ldst(LdStOp::LdrW, X17, X17, AddrMode::Unscaled(-4)));
    a.emit(A64Inst::ldst(LdStOp::StrW, X16, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, dst, len));
    a.emit(A64Inst::ldst(LdStOp::StrW, X17, X16, AddrMode::Unscaled(-4)));
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 8..=15 bytes: two overlapping 8B loads before two 8B stores.
    a.bind(ge8);
    a.emit(A64Inst::cmp_imm(Size::X, len, 16));
    a.b_cond(Cond::Hs, ge16);
    a.emit(A64Inst::ldst(LdStOp::LdrX, X16, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, src, len));
    a.emit(A64Inst::ldst(LdStOp::LdrX, X17, X17, AddrMode::Unscaled(-8)));
    a.emit(A64Inst::ldst(LdStOp::StrX, X16, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, dst, len));
    a.emit(A64Inst::ldst(LdStOp::StrX, X17, X16, AddrMode::Unscaled(-8)));
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 16..=32 bytes: two overlapping 16B NEON loads before two 16B stores.
    a.bind(ge16);
    a.emit(A64Inst::cmp_imm(Size::X, len, 32));
    a.b_cond(Cond::Hi, gt32);
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::Q,
        rt: q0,
        rn: src,
        mode: AddrMode::Scaled(0),
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::Q,
        rt: q1,
        rn: X16,
        mode: AddrMode::Unscaled(-16),
    });
    a.emit(A64Inst::LoadStoreFp {
        load: false,
        size: FpMemSize::Q,
        rt: q0,
        rn: dst,
        mode: AddrMode::Scaled(0),
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
    a.emit(A64Inst::LoadStoreFp {
        load: false,
        size: FpMemSize::Q,
        rt: q1,
        rn: X17,
        mode: AddrMode::Unscaled(-16),
    });
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 33..=128 bytes: overlapping NEON `ldp q`/`stp q` without calling libc `memcpy`.
    a.bind(gt32);
    a.emit(A64Inst::cmp_imm(Size::X, len, 128));
    a.b_cond(Cond::Hi, slow);
    a.emit(A64Inst::cmp_imm(Size::X, len, 64));
    a.b_cond(Cond::Hi, gt64);

    // 33..=64 bytes: two overlapping 32B NEON pairs.
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q0,
        rt2: q1,
        rn: src,
        mode: PairMode::Offset,
        offset: 0,
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q2,
        rt2: q3,
        rn: X16,
        mode: PairMode::Offset,
        offset: -32,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q0,
        rt2: q1,
        rn: dst,
        mode: PairMode::Offset,
        offset: 0,
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q2,
        rt2: q3,
        rn: X17,
        mode: PairMode::Offset,
        offset: -32,
    });
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 65..=128 bytes: four overlapping 32B NEON pairs.
    a.bind(gt64);
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q0,
        rt2: q1,
        rn: src,
        mode: PairMode::Offset,
        offset: 0,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q2,
        rt2: q3,
        rn: src,
        mode: PairMode::Offset,
        offset: 32,
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q4,
        rt2: q5,
        rn: X16,
        mode: PairMode::Offset,
        offset: -64,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q6,
        rt2: q7,
        rn: X16,
        mode: PairMode::Offset,
        offset: -32,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q0,
        rt2: q1,
        rn: dst,
        mode: PairMode::Offset,
        offset: 0,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q2,
        rt2: q3,
        rn: dst,
        mode: PairMode::Offset,
        offset: 32,
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q4,
        rt2: q5,
        rn: X17,
        mode: PairMode::Offset,
        offset: -64,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q6,
        rt2: q7,
        rn: X17,
        mode: PairMode::Offset,
        offset: -32,
    });
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // len > 128: fallback to libc `memcpy(x0, x1, x2)` (`x0..x2` untouched).
    a.bind(slow);
    if tail_branch {
        a.b_sym(sym, 0);
    } else {
        if let Some(labels) = non_invoke_call_labels {
            let lbl = a.new_label();
            a.bind(lbl);
            labels.push(lbl);
        }
        a.bl_sym(sym, 0);
    }

    a.bind(done);
    if tail_branch {
        a.emit(A64Inst::ret());
    }
}

/// Emits the shared frameless module-local `__wz_copy_dyn_32` helper stub:
/// handles `0..=128` byte copies inline and tail-branches (`b memcpy`) for `len > 128`,
/// preserving `x30` with zero stack frame.
pub(crate) fn emit_copy_dyn_32_stub(
    format: ObjectFormat,
    sym: SymRef,
    memcpy_sym: SymRef,
) -> Result<OutlinedFunction, CodegenError> {
    let mut a = Assembler::new();
    emit_copy_dyn_32_body(
        &mut a,
        Gpr::new(0),
        Gpr::new(1),
        Gpr::new(2),
        memcpy_sym,
        true,
        None,
    );
    let asm = a
        .finish()
        .map_err(|err| CodegenError::new(format!("wz-arm64: __wz_copy_dyn_32 asm error: {err:?}")))?;
    let relocs = asm.obj_relocs_for(format);
    let unwind = match format {
        ObjectFormat::MachO => UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAMELESS,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        },
        ObjectFormat::Elf => UnwindRecord::DwarfCfi {
            cfi_ops: Vec::new(),
            lsda: None,
            personality: None,
        },
        ObjectFormat::Coff => UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: Vec::new(),
                unwind_codes: vec![0xE4], // END
            },
            handler: None,
            seh_func_info: None,
        },
        ObjectFormat::Wasm => {
            return Err(CodegenError::unsupported("Wasm object format in wz-arm64"));
        }
    };
    Ok(OutlinedFunction {
        sym,
        name: "__wz_copy_dyn_32".to_owned(),
        bytes: asm.code,
        relocs,
        align: asm.align.max(4),
        unwind,
    })
}
