//! Target register environment (`MachineEnv`, spec 05 §1.2).

use crate::error::RegallocError;
use crate::types::{PReg, PRegSet, RegClass};

/// Per-class register pools.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassRegs {
    /// Allocatable caller-saved registers, in preference order (probed first).
    pub preferred_caller_saved: Vec<PReg>,
    /// Allocatable callee-saved registers, in preference order (a newly dirtied one
    /// costs a prologue/epilogue save, reported via `clobbered_callee_saved`).
    pub non_preferred_callee_saved: Vec<PReg>,
    /// Non-allocatable scratch registers usable by the allocator for parallel-move
    /// cycle breaking and memory-to-memory moves (e.g. ARM64 `x16`/`x17`). The allocator
    /// only uses them transiently inside one edit group; they never hold a value across
    /// an instruction.
    pub scratch: Vec<PReg>,
}

/// Target register environment supplied by each backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineEnv {
    /// Register pools, indexed by [`RegClass::index`].
    pub classes: [ClassRegs; RegClass::COUNT],
    /// Unallocatable registers (e.g. `sp`, `x18`, `x29`, `rsp`). Informational: any
    /// register not listed in a pool is never allocated.
    pub reserved: PRegSet,
    /// Physical register aliasing: each entry `(p, set)` declares that `p` overlaps every
    /// register in `set` (the relation is made symmetric internally). Registers not
    /// mentioned alias only themselves. ARM64 leaves this empty.
    pub aliases: Vec<(PReg, PRegSet)>,
    /// Spill size in bytes per class (used for non-scalable classes).
    pub spill_size: [u32; RegClass::COUNT],
    /// Spill alignment in bytes per class (used for non-scalable classes).
    pub spill_align: [u32; RegClass::COUNT],
    /// Whether each register class spills into a scalable bank rather than the fixed
    /// stack frame (`ScalableVec` -> Z bank, `Predicate` -> P bank).
    pub is_scalable: [bool; RegClass::COUNT],
    /// Spill slot size in bank-native scalable units for scalable classes (e.g., `1` for
    /// `ScalableVec` = `1 × VL = 16B × vscale`, `1` for `Predicate` = `1 × PL = 2B × vscale`).
    /// For scalable classes, `SpillSlotDesc::{offset, size}` are in these bank units and
    /// `SpillSlotDesc::align` is `1`.
    pub spill_vscale_units: [u32; RegClass::COUNT],
    /// Final fixed spill-area size is rounded up to this alignment.
    pub stack_align: u32,
}

impl MachineEnv {
    /// Default spill sizes (`Gpr64` 8, `Vec128` 16, `Vec256` 32, `Vec512` 64, `Predicate` 8, `ScalableVec` 16).
    pub const DEFAULT_SPILL_SIZE: [u32; RegClass::COUNT] = [8, 16, 32, 64, 8, 16];
    /// Default spill alignments (equal to sizes).
    pub const DEFAULT_SPILL_ALIGN: [u32; RegClass::COUNT] = [8, 16, 32, 64, 8, 16];
    /// Default scalable spill slot sizes in bank-native units (`ScalableVec` = `1 × VL`).
    pub const DEFAULT_SPILL_VSCALE_UNITS: [u32; RegClass::COUNT] = [0, 0, 0, 0, 0, 1];

    /// Creates an environment with empty pools and the default spill layout, taking
    /// the stack alignment from `target`.
    pub fn new(target: &wz_target::TargetSpec) -> Self {
        let mut env = Self::empty();
        env.stack_align = target.stack_alignment() as u32;
        env
    }

    /// Creates an environment with empty pools, default spill layout and 16-byte stack alignment.
    pub fn empty() -> Self {
        Self {
            classes: Default::default(),
            reserved: PRegSet::empty(),
            aliases: Vec::new(),
            spill_size: Self::DEFAULT_SPILL_SIZE,
            spill_align: Self::DEFAULT_SPILL_ALIGN,
            is_scalable: [false; RegClass::COUNT],
            spill_vscale_units: Self::DEFAULT_SPILL_VSCALE_UNITS,
            stack_align: 16,
        }
    }

    /// Pools of `class`.
    pub fn class(&self, class: RegClass) -> &ClassRegs {
        &self.classes[class.index()]
    }

    /// `alias_mask(p)`: every register overlapping `p` (always includes `p`).
    pub fn alias_mask(&self, p: PReg) -> PRegSet {
        let mut s = PRegSet::empty().with(p);
        for (a, set) in &self.aliases {
            if *a == p {
                s = s.union(*set);
            } else if set.contains(p) {
                s.insert(*a);
            }
        }
        s
    }

    /// The set of allocatable registers of `class`.
    pub fn allocatable(&self, class: RegClass) -> PRegSet {
        let c = self.class(class);
        PRegSet::from_slice(&c.preferred_caller_saved)
            .union(PRegSet::from_slice(&c.non_preferred_callee_saved))
    }

    /// The set of all allocatable callee-saved registers (all classes).
    pub fn callee_saved(&self) -> PRegSet {
        self.classes
            .iter()
            .fold(PRegSet::empty(), |acc, c| acc.union(PRegSet::from_slice(&c.non_preferred_callee_saved)))
    }

    /// Checks internal consistency: valid IDs, disjoint pools, scratch/reserved registers
    /// not allocatable (including across physical register aliases), and valid fixed/scalable
    /// spill layouts.
    pub fn validate(&self) -> Result<(), RegallocError> {
        let mut seen = PRegSet::empty();
        let mut all_alloc = PRegSet::empty();
        let mut all_scratch = PRegSet::empty();
        for class in RegClass::ALL {
            let c = self.class(class);
            for &r in c
                .preferred_caller_saved
                .iter()
                .chain(&c.non_preferred_callee_saved)
            {
                if !r.is_valid() {
                    return Err(RegallocError::invalid_env(format!("invalid register id {r} in {class:?}")));
                }
                if seen.contains(r) {
                    return Err(RegallocError::invalid_env(format!("register {r} listed twice")));
                }
                if self.reserved.contains(r) {
                    return Err(RegallocError::invalid_env(format!("reserved register {r} listed in a pool")));
                }
                seen.insert(r);
                all_alloc.insert(r);
            }
            for &s in &c.scratch {
                if !s.is_valid() {
                    return Err(RegallocError::invalid_env(format!("invalid register id {s} in {class:?}")));
                }
                if seen.contains(s) {
                    return Err(RegallocError::invalid_env(format!("register {s} listed twice")));
                }
                if self.reserved.contains(s) {
                    return Err(RegallocError::invalid_env(format!("reserved register {s} listed in a pool")));
                }
                seen.insert(s);
                all_scratch.insert(s);
            }
            let ci = class.index();
            if self.is_scalable[ci] {
                if !matches!(class, RegClass::ScalableVec | RegClass::Predicate) {
                    return Err(RegallocError::invalid_env(format!(
                        "scalable spill bank not supported for {class:?}"
                    )));
                }
                if self.spill_vscale_units[ci] == 0 {
                    return Err(RegallocError::invalid_env(format!(
                        "scalable class {class:?} must have spill_vscale_units > 0"
                    )));
                }
            } else {
                let size = self.spill_size[ci];
                let align = self.spill_align[ci];
                if size == 0 || !align.is_power_of_two() {
                    return Err(RegallocError::invalid_env(format!("bad spill layout for {class:?}")));
                }
            }
        }
        for r in all_alloc.iter() {
            let mask = self.alias_mask(r);
            if mask.intersects(&self.reserved) {
                return Err(RegallocError::invalid_env(format!(
                    "allocatable register {r} aliases a reserved register"
                )));
            }
            if mask.intersects(&all_scratch) {
                return Err(RegallocError::invalid_env(format!(
                    "allocatable register {r} aliases a scratch register"
                )));
            }
        }
        for s in all_scratch.iter() {
            if self.alias_mask(s).intersects(&self.reserved) {
                return Err(RegallocError::invalid_env(format!(
                    "scratch register {s} aliases a reserved register"
                )));
            }
        }
        if !self.stack_align.is_power_of_two() {
            return Err(RegallocError::invalid_env("stack alignment must be a power of two".into()));
        }
        Ok(())
    }
}

/// Returns the `(save_reg, save_class)` to save and reload around borrowing `reg` as a
/// memory-to-memory victim temporary.
///
/// When `has_aliases` is `true` and [`RegClass::ScalableVec`] uses a scalable spill bank,
/// writing a narrower aliased register (e.g. AArch64 `v7`) zeroes upper lanes `z[VL-1:128]`.
/// Upgrading the save/reload to the aliased `ScalableVec` register preserves the full vector.
#[inline]
pub(crate) fn victim_save_for(
    env: &MachineEnv,
    alias_masks: &[PRegSet],
    has_aliases: bool,
    reg: PReg,
    default: RegClass,
) -> (PReg, RegClass) {
    let sv = RegClass::ScalableVec;
    if !has_aliases || default == sv || !env.is_scalable[sv.index()] {
        return (reg, default);
    }
    let mask = alias_masks[reg.index()];
    let sv_regs = env.class(sv);
    for &z in sv_regs
        .preferred_caller_saved
        .iter()
        .chain(&sv_regs.non_preferred_callee_saved)
        .chain(&sv_regs.scratch)
    {
        if mask.contains(z) {
            return (z, sv);
        }
    }
    (reg, default)
}

/// Precomputed per-register facts for the full allocator.
#[derive(Clone, Debug)]
pub(crate) struct EnvInfo {
    pub class_of: Vec<Option<RegClass>>,
    pub callee_saved: PRegSet,
    pub allocatable: [PRegSet; RegClass::COUNT],
    pub scratch: [Vec<PReg>; RegClass::COUNT],
    /// Alias lists (including the register itself), indexed by `PReg`.
    pub aliases: Vec<Vec<PReg>>,
    pub alias_masks: Vec<PRegSet>,
    /// `true` iff any register aliases another register (false on ARM64, true on x86-64).
    pub has_aliases: bool,
    pub caller: [Vec<PReg>; RegClass::COUNT],
    pub callee: [Vec<PReg>; RegClass::COUNT],
}

impl EnvInfo {
    pub fn new(env: &MachineEnv) -> Self {
        let mut class_of = vec![None; PReg::NUM];
        let mut allocatable = [PRegSet::empty(); RegClass::COUNT];
        let mut scratch: [Vec<PReg>; RegClass::COUNT] = Default::default();
        let mut caller: [Vec<PReg>; RegClass::COUNT] = Default::default();
        let mut callee: [Vec<PReg>; RegClass::COUNT] = Default::default();
        for class in RegClass::ALL {
            let c = env.class(class);
            for &r in c.preferred_caller_saved.iter().chain(&c.non_preferred_callee_saved) {
                class_of[r.index()] = Some(class);
            }
            allocatable[class.index()] = env.allocatable(class);
            scratch[class.index()] = c.scratch.clone();
            caller[class.index()] = c.preferred_caller_saved.clone();
            callee[class.index()] = c.non_preferred_callee_saved.clone();
        }
        let mut alias_masks = Vec::with_capacity(PReg::NUM);
        let mut aliases = Vec::with_capacity(PReg::NUM);
        let mut has_aliases = false;
        for i in 0..PReg::NUM {
            let p = PReg(i as u8);
            let m = env.alias_mask(p);
            if m != PRegSet::empty().with(p) {
                has_aliases = true;
            }
            aliases.push(m.iter().collect());
            alias_masks.push(m);
        }
        Self {
            class_of,
            callee_saved: env.callee_saved(),
            allocatable,
            scratch,
            aliases,
            alias_masks,
            has_aliases,
            caller,
            callee,
        }
    }
}
