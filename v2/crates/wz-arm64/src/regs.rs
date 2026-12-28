//! Physical register numbering shared with `wz-regalloc` and the Apple ARM64
//! register environment (spec 05 §5).
//!
//! `PReg` ids: general registers `x0..=x30` map to `0..=30`; SIMD/FP registers
//! `v0..=v31` map to `32..=63`. `sp`/`xzr` are never allocated and have no id.
//!
//! Allocation policy (`aarch64-apple-darwin`):
//! - `x0..=x15`: caller-saved, allocatable.
//! - `x16`: allocator scratch (parallel-move cycles, memory-to-memory moves);
//!   never holds a value across an instruction.
//! - `x17`: emission scratch (large frame offsets, constants inside pseudo
//!   instructions); never allocated and never used by allocator edits.
//! - `x18`: platform register, never touched. `x29`/`x30`: frame pointer / link.
//! - `x19..=x28`: callee-saved.
//! - `v0..=v7`, `v16..=v30`: caller-saved; `v31` is the allocator's FP scratch.
//! - `v8..=v15`: callee-saved for their low 64 bits only. This backend only keeps
//!   scalar (`<= 64`-bit) values in vector registers (SIMD vectors fail closed),
//!   so it treats them as callee-saved and preserves `d8..=d15` in the prologue.

use wz_regalloc::{ClassRegs, MachineEnv, PReg, PRegSet, RegClass};
use wz_target::{CallingConv, Os};

use crate::enc::{Gpr, VReg};

/// Allocator scratch GPR.
pub const SCRATCH_ALLOC: Gpr = Gpr::IP0;
/// Emission scratch GPR (exclusive to this crate's pseudo-instruction expansion).
pub const SCRATCH_EMIT: Gpr = Gpr::IP1;

/// First `PReg` id of the vector bank.
pub const VEC_BASE: u8 = 32;

/// `PReg` of `xN`.
pub const fn px(n: u8) -> PReg {
    PReg(n)
}

/// `PReg` of `vN`.
pub const fn pv(n: u8) -> PReg {
    PReg(VEC_BASE + n)
}

/// Whether `p` is a vector register.
pub const fn is_vec(p: PReg) -> bool {
    p.0 >= VEC_BASE && p.0 < VEC_BASE + 32
}

/// The general register of a GPR `PReg`.
pub fn gpr(p: PReg) -> Gpr {
    debug_assert!(p.0 <= 30, "not a general register: {p}");
    Gpr::new(p.0)
}

/// The vector register of a vector `PReg`.
pub fn vreg(p: PReg) -> VReg {
    debug_assert!(is_vec(p), "not a vector register: {p}");
    VReg::new(p.0 - VEC_BASE)
}

/// Argument GPRs `x0..=x7`.
pub const ARG_GPRS: [PReg; 8] = [px(0), px(1), px(2), px(3), px(4), px(5), px(6), px(7)];
/// Argument FP registers `v0..=v7`.
pub const ARG_FPRS: [PReg; 8] = [pv(0), pv(1), pv(2), pv(3), pv(4), pv(5), pv(6), pv(7)];
/// Indirect-result register `x8`.
pub const SRET_REG: PReg = px(8);

/// Callee-saved GPR pairs in compact-unwind order.
pub const CSR_GPR_PAIRS: [(u8, u8); 5] = [(19, 20), (21, 22), (23, 24), (25, 26), (27, 28)];
/// Callee-saved FP pairs in compact-unwind order (`d8..=d15`).
pub const CSR_FPR_PAIRS: [(u8, u8); 4] = [(8, 9), (10, 11), (12, 13), (14, 15)];

const STD_CSR_GPRS: [u8; 10] = [19, 20, 21, 22, 23, 24, 25, 26, 27, 28];
const EXT_CSR_GPRS: [u8; 17] = [
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 9, 10, 11, 12, 13, 14, 15,
];
const STD_CSR_VREGS: [u8; 8] = [8, 9, 10, 11, 12, 13, 14, 15];
const ALL_CSR_VREGS: [u8; 32] = [
    8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    0, 1, 2, 3, 4, 5, 6, 7,
];

/// Callee-saved GPR numbers for `cc` (excluding `x29`/`x30`, which are managed by the frame record).
pub const fn callee_saved_gprs_for_cc(cc: CallingConv) -> &'static [u8] {
    match cc {
        CallingConv::PreserveMost | CallingConv::Cold | CallingConv::PreserveAll => &EXT_CSR_GPRS,
        _ => &STD_CSR_GPRS,
    }
}

/// Callee-saved SIMD/FP register numbers for `cc`.
pub const fn callee_saved_vregs_for_cc(cc: CallingConv) -> &'static [u8] {
    match cc {
        CallingConv::PreserveAll => &ALL_CSR_VREGS,
        _ => &STD_CSR_VREGS,
    }
}

/// Returns `true` when `cc` preserves full 128-bit `q` vector registers rather than 64-bit `d` lows.
pub const fn callee_saved_vregs_are_128bit(cc: CallingConv) -> bool {
    matches!(cc, CallingConv::Cold | CallingConv::PreserveAll)
}

/// Exact set of callee-saved physical GPR and SIMD/FP registers for `cc`.
pub fn callee_saved_reg_set_for_cc(cc: CallingConv) -> PRegSet {
    let mut s = PRegSet::empty();
    for &g in callee_saved_gprs_for_cc(cc) {
        s.insert(px(g));
    }
    for &v in callee_saved_vregs_for_cc(cc) {
        s.insert(pv(v));
    }
    s
}

/// Builds the AArch64 allocation environment for `(os, cc)`.
pub fn env_for_os_and_cc(os: Os, cc: CallingConv) -> MachineEnv {
    if !matches!(
        cc,
        CallingConv::PreserveMost | CallingConv::Cold | CallingConv::PreserveAll
    ) {
        return env_for_os(os);
    }
    let mut env = MachineEnv::empty();
    env.stack_align = 16;
    let mut gpr_caller = Vec::new();
    if os == Os::Linux {
        gpr_caller.push(px(18));
    }
    gpr_caller.push(px(8));
    gpr_caller.extend((0..=7).rev().map(px));
    let mut gpr_callee: Vec<PReg> = (19..=28).map(px).collect();
    gpr_callee.extend((9..=15).map(px));
    env.classes[RegClass::Gpr64.index()] = ClassRegs {
        preferred_caller_saved: gpr_caller,
        non_preferred_callee_saved: gpr_callee,
        scratch: vec![px(16)],
    };
    if cc == CallingConv::PreserveAll {
        let mut vec_callee: Vec<PReg> = (8..=15).map(pv).collect();
        vec_callee.extend((16..=30).map(pv));
        vec_callee.extend((0..=7).rev().map(pv));
        env.classes[RegClass::Vec128.index()] = ClassRegs {
            preferred_caller_saved: Vec::new(),
            non_preferred_callee_saved: vec_callee,
            scratch: vec![pv(31)],
        };
    } else {
        let mut vec_caller: Vec<PReg> = (4..=7).rev().map(pv).collect();
        vec_caller.extend((16..=30).map(pv));
        vec_caller.extend((0..=3).rev().map(pv));
        env.classes[RegClass::Vec128.index()] = ClassRegs {
            preferred_caller_saved: vec_caller,
            non_preferred_callee_saved: (8..=15).map(pv).collect(),
            scratch: vec![pv(31)],
        };
    }
    env.reserved = match os {
        Os::Linux | Os::Wasi | Os::Unknown => PRegSet::from_slice(&[px(17), px(29), px(30)]),
        Os::MacOs | Os::Windows => PRegSet::from_slice(&[px(17), px(18), px(29), px(30)]),
    };
    env
}

/// Registers clobbered by a call under `cc` on Darwin / Windows ARM64.
pub fn caller_clobbers_for_cc(cc: CallingConv) -> PRegSet {
    caller_clobbers_for_os_and_cc(Os::MacOs, cc)
}

/// Registers clobbered by a call under `(os, cc)`.
///
/// Note: for `CallingConv::PreserveAll`, no vector registers are clobbered by default;
/// call sites insert the call's actual return registers into the clobber set.
pub fn caller_clobbers_for_os_and_cc(os: Os, cc: CallingConv) -> PRegSet {
    match cc {
        CallingConv::PreserveMost | CallingConv::Cold => {
            let mut s = PRegSet::empty();
            for n in 0..=8 {
                s.insert(px(n));
            }
            if os == Os::Linux {
                s.insert(px(18));
            }
            for n in 0..=7 {
                s.insert(pv(n));
            }
            for n in 16..=30 {
                s.insert(pv(n));
            }
            s
        }
        CallingConv::PreserveAll => {
            let mut s = PRegSet::empty();
            for n in 0..=8 {
                s.insert(px(n));
            }
            if os == Os::Linux {
                s.insert(px(18));
            }
            s
        }
        _ => call_clobbers_for_os(os),
    }
}

/// Consecutive caller-saved vector register pair reserved as fixed operands for
/// 2-register `tbl` shuffles (`{v28.16b, v29.16b}`).
pub const VEC_TBL2_LO: PReg = pv(28);
pub const VEC_TBL2_HI: PReg = pv(29);

/// Base physical register index for consecutive 2..=4 vector tuples (`v24..=v27`)
/// used by NEON interleaving structure loads/stores (`ld2`/`ld3`/`ld4`/`st2`/`st3`/`st4`).
pub const VEC_STRUCT_BASE: u8 = 24;

/// Low-16 caller-saved vector register reserved for halfword `VecIndexed` (`H4`/`H8`,
/// which architecturally requires `rm.hw() < 16`).
pub const VEC_INDEXED_H_REG: PReg = pv(7);

/// Returns `true` if `p` is an AAPCS64 callee-saved register (`x19..=x28`, `d8..=d15`, `x29`, `x30`).
pub const fn is_callee_saved(p: PReg) -> bool {
    (p.0 >= 19 && p.0 <= 30) || (p.0 >= VEC_BASE + 8 && p.0 <= VEC_BASE + 15)
}

/// Builds the Apple ARM64 allocation environment (`x18` strictly reserved).
pub fn apple_env() -> MachineEnv {
    env_for_os(Os::MacOs)
}

/// Builds the AArch64 allocation environment for `os`.
///
/// - On macOS (`AppleAapcs64`) and Windows ARM64, `x18` is platform-reserved and never allocated.
/// - On Linux (`Aapcs64`), `x18` is an allocatable caller-saved register (spec 05 §5).
pub fn env_for_os(os: Os) -> MachineEnv {
    let mut env = MachineEnv::empty();
    env.stack_align = 16;
    // Temporaries first, argument registers last (they are mostly pinned by calls).
    let mut gpr_caller: Vec<PReg> = (9..=15).map(px).collect();
    if os == Os::Linux {
        gpr_caller.push(px(18));
    }
    gpr_caller.push(px(8));
    gpr_caller.extend((0..=7).rev().map(px));
    env.classes[RegClass::Gpr64.index()] = ClassRegs {
        preferred_caller_saved: gpr_caller,
        non_preferred_callee_saved: (19..=28).map(px).collect(),
        scratch: vec![px(16)],
    };
    // Prefer caller-saved `v4..=v7` (< 16, rarely used for call arguments) before
    // `v16..=v30` so halfword NEON indexed-element ops (`v0..=v15` only) fuse cleanly
    // while keeping `v0..=v3` last to avoid clobbering primary FP argument registers.
    let mut vec_caller: Vec<PReg> = (4..=7).rev().map(pv).collect();
    vec_caller.extend((16..=30).map(pv));
    vec_caller.extend((0..=3).rev().map(pv));
    env.classes[RegClass::Vec128.index()] = ClassRegs {
        preferred_caller_saved: vec_caller,
        non_preferred_callee_saved: (8..=15).map(pv).collect(),
        scratch: vec![pv(31)],
    };
    env.reserved = match os {
        Os::Linux | Os::Wasi | Os::Unknown => PRegSet::from_slice(&[px(17), px(29), px(30)]),
        Os::MacOs | Os::Windows => PRegSet::from_slice(&[px(17), px(18), px(29), px(30)]),
    };
    env
}

/// Registers clobbered by a call under the Apple / Windows ARM64 convention
/// (allocatable ones only; `x16`/`x17`/`x18`/`x30` are never allocated).
pub fn call_clobbers() -> PRegSet {
    call_clobbers_for_os(Os::MacOs)
}

/// Registers clobbered by a call under the AArch64 ABI for `os`.
pub fn call_clobbers_for_os(os: Os) -> PRegSet {
    let mut s = PRegSet::empty();
    for n in 0..=15 {
        s.insert(px(n));
    }
    if os == Os::Linux {
        s.insert(px(18));
    }
    for n in 0..=7 {
        s.insert(pv(n));
    }
    for n in 16..=30 {
        s.insert(pv(n));
    }
    s
}

/// Registers clobbered by the Darwin thread-local-variable accessor
/// (`x0`, `x8`, `x16`, `x17`, `x30`; only the allocatable ones are listed).
pub fn tlv_clobbers() -> PRegSet {
    PRegSet::from_slice(&[px(0), px(8)])
}

/// Registers clobbered by Linux ELF64 AArch64 `TLSDESC` dynamic TLS access.
///
/// Per the AArch64 TLSDESC ABI, the resolver call (`blr x1`) clobbers only
/// `x0`, `x30` (`lr`), and `NZCV`; the emitted sequence also uses `x1` for
/// the resolver pointer and `mrs x1, tpidr_el0`. All other GPRs (`x2..=x29`)
/// and all SIMD/FP registers (`v0..=v31`) are preserved.
pub fn tlsdesc_clobbers() -> PRegSet {
    PRegSet::from_slice(&[px(0), px(1)])
}
