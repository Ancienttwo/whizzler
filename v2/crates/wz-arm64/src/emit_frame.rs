//! Classic pre-index / post-index callee-saved register save and restore emission
//! for AArch64 prologues and epilogues (including `PreserveMost`, `Cold`, and
//! `PreserveAll` extra GPRs `x9..=x15` and 128-bit `q` register saves).

use wz_target::Os;

use crate::enc::{A64Inst, AddrMode, Assembler, FpMemSize, Gpr, LdStOp, PairMode, PairOp, VReg};
use crate::frame::FrameLayout;

/// Emits pre-indexed callee-saved pushes for `layout` (in prologue order).
pub(crate) fn emit_classic_csr_saves(a: &mut Assembler, layout: &FrameLayout) {
    let win_pair_order = layout.os == Os::Windows;
    for &(lo, hi) in &layout.gpr_pairs {
        let (rt, rt2) = if win_pair_order {
            (Gpr::new(lo), Gpr::new(hi))
        } else {
            (Gpr::new(hi), Gpr::new(lo))
        };
        a.emit(A64Inst::LoadStorePair {
            op: PairOp::StpX,
            rt,
            rt2,
            rn: Gpr::SP,
            mode: PairMode::PreIndex,
            offset: -16,
        });
    }
    if let Some(r) = layout.gpr_single {
        a.emit(A64Inst::LoadStore {
            op: LdStOp::StrX,
            rt: Gpr::new(r),
            rn: Gpr::SP,
            mode: AddrMode::PreIndex(-16),
        });
    }
    for &(lo, hi) in &layout.fpr_pairs {
        let (rt, rt2) = if win_pair_order {
            (VReg::new(lo), VReg::new(hi))
        } else {
            (VReg::new(hi), VReg::new(lo))
        };
        a.emit(A64Inst::LoadStorePairFp {
            load: false,
            size: FpMemSize::D,
            rt,
            rt2,
            rn: Gpr::SP,
            mode: PairMode::PreIndex,
            offset: -16,
        });
    }
    for &(lo, hi) in &layout.qpr_pairs {
        let (rt, rt2) = if win_pair_order {
            (VReg::new(lo), VReg::new(hi))
        } else {
            (VReg::new(hi), VReg::new(lo))
        };
        a.emit(A64Inst::LoadStorePairFp {
            load: false,
            size: FpMemSize::Q,
            rt,
            rt2,
            rn: Gpr::SP,
            mode: PairMode::PreIndex,
            offset: -32,
        });
    }
    if let Some(r) = layout.qpr_single {
        a.emit(A64Inst::LoadStoreFp {
            load: false,
            size: FpMemSize::Q,
            rt: VReg::new(r),
            rn: Gpr::SP,
            mode: AddrMode::PreIndex(-16),
        });
    }
}

/// Emits post-indexed callee-saved pops for `layout` (exact reverse of [`emit_classic_csr_saves`]).
pub(crate) fn emit_classic_csr_restores(a: &mut Assembler, layout: &FrameLayout) {
    let win_pair_order = layout.os == Os::Windows;
    if let Some(r) = layout.qpr_single {
        a.emit(A64Inst::LoadStoreFp {
            load: true,
            size: FpMemSize::Q,
            rt: VReg::new(r),
            rn: Gpr::SP,
            mode: AddrMode::PostIndex(16),
        });
    }
    for &(lo, hi) in layout.qpr_pairs.iter().rev() {
        let (rt, rt2) = if win_pair_order {
            (VReg::new(lo), VReg::new(hi))
        } else {
            (VReg::new(hi), VReg::new(lo))
        };
        a.emit(A64Inst::LoadStorePairFp {
            load: true,
            size: FpMemSize::Q,
            rt,
            rt2,
            rn: Gpr::SP,
            mode: PairMode::PostIndex,
            offset: 32,
        });
    }
    for &(lo, hi) in layout.fpr_pairs.iter().rev() {
        let (rt, rt2) = if win_pair_order {
            (VReg::new(lo), VReg::new(hi))
        } else {
            (VReg::new(hi), VReg::new(lo))
        };
        a.emit(A64Inst::LoadStorePairFp {
            load: true,
            size: FpMemSize::D,
            rt,
            rt2,
            rn: Gpr::SP,
            mode: PairMode::PostIndex,
            offset: 16,
        });
    }
    if let Some(r) = layout.gpr_single {
        a.emit(A64Inst::LoadStore {
            op: LdStOp::LdrX,
            rt: Gpr::new(r),
            rn: Gpr::SP,
            mode: AddrMode::PostIndex(16),
        });
    }
    for &(lo, hi) in layout.gpr_pairs.iter().rev() {
        let (rt, rt2) = if win_pair_order {
            (Gpr::new(lo), Gpr::new(hi))
        } else {
            (Gpr::new(hi), Gpr::new(lo))
        };
        a.emit(A64Inst::LoadStorePair {
            op: PairOp::LdpX,
            rt,
            rt2,
            rn: Gpr::SP,
            mode: PairMode::PostIndex,
            offset: 16,
        });
    }
}
