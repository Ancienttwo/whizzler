//! Spill-slot and parallel-move helpers for the fast `-O0` allocator.
//!
//! Manages three independent spill banks matching [`crate::resolve`]:
//! - Fixed stack frame bank (`!env.is_scalable[c]`): byte offsets aligned to `spill_align[c]`.
//! - Scalable vector (Z) bank (`env.is_scalable[c] && class == RegClass::ScalableVec`).
//! - Scalable predicate (P) bank (`env.is_scalable[c] && class == RegClass::Predicate`).

use crate::env::{self, MachineEnv};
use crate::output::{AllocOutput, SpillSlotDesc};
use crate::parallel_move::MoveCtx;
use crate::types::{PReg, PRegSet, RegClass, SpillSlot};

const NONE: u32 = u32::MAX;

/// Bump/recycle spill-slot allocator for `-O0` across fixed, scalable Z, and scalable P banks.
pub(crate) struct SlotAlloc<'e, 's> {
    env: &'e MachineEnv,
    slots: &'s mut Vec<SpillSlotDesc>,
    frame_cursor: u32,
    max_align: u32,
    z_cursor: u32,
    p_cursor: u32,
    free_local: &'s mut [Vec<u32>; RegClass::COUNT],
    emergency: [[u32; 2]; RegClass::COUNT],
}

impl<'e, 's> SlotAlloc<'e, 's> {
    pub(crate) fn new(
        env: &'e MachineEnv,
        slots: &'s mut Vec<SpillSlotDesc>,
        free_local: &'s mut [Vec<u32>; RegClass::COUNT],
    ) -> Self {
        slots.clear();
        for fl in free_local.iter_mut() {
            fl.clear();
        }
        Self {
            env,
            slots,
            frame_cursor: 0,
            max_align: 1,
            z_cursor: 0,
            p_cursor: 0,
            free_local,
            emergency: [[NONE; 2]; RegClass::COUNT],
        }
    }

    pub(crate) fn alloc_fresh(&mut self, class: RegClass) -> Option<u32> {
        let c = class.index();
        if self.env.is_scalable[c] {
            let size = self.env.spill_vscale_units[c];
            let cursor = match class {
                RegClass::ScalableVec => &mut self.z_cursor,
                RegClass::Predicate => &mut self.p_cursor,
                _ => return None,
            };
            let off = *cursor;
            let end = off.checked_add(size)?;
            if off > i32::MAX as u32 {
                return None;
            }
            let id = self.slots.len() as u32;
            self.slots.push(SpillSlotDesc {
                offset: off as i32,
                size,
                align: 1,
                class,
                is_scalable: true,
            });
            *cursor = end;
            return Some(id);
        }

        let size = self.env.spill_size[c];
        let align = self.env.spill_align[c];
        let off = self.frame_cursor.checked_next_multiple_of(align)?;
        let end = off.checked_add(size)?;
        if off > i32::MAX as u32 {
            return None;
        }
        let id = self.slots.len() as u32;
        self.slots.push(SpillSlotDesc {
            offset: off as i32,
            size,
            align,
            class,
            is_scalable: false,
        });
        self.frame_cursor = end;
        self.max_align = self.max_align.max(align);
        Some(id)
    }

    pub(crate) fn alloc_local(&mut self, class: RegClass) -> Option<u32> {
        if let Some(id) = self.free_local[class.index()].pop() {
            return Some(id);
        }
        self.alloc_fresh(class)
    }

    pub(crate) fn recycle_local(&mut self, class: RegClass, slot: u32) {
        self.free_local[class.index()].push(slot);
    }

    pub(crate) fn emergency_slot(&mut self, class: RegClass, idx: usize) -> Option<SpillSlot> {
        let e = self.emergency[class.index()][idx];
        if e != NONE {
            return Some(SpillSlot(e));
        }
        let id = self.alloc_fresh(class)?;
        self.emergency[class.index()][idx] = id;
        Some(SpillSlot(id))
    }

    pub(crate) fn finish(self, out: &mut AllocOutput) -> bool {
        let Some(frame_size) = self
            .frame_cursor
            .checked_next_multiple_of(self.env.stack_align.max(1))
        else {
            return false;
        };
        std::mem::swap(&mut out.spill_slots.slots, self.slots);
        out.spill_slots.frame_size = frame_size;
        out.spill_slots.max_align = self.max_align;
        out.spill_slots.scalable_z_units = self.z_cursor;
        out.spill_slots.scalable_p_units = self.p_cursor;
        true
    }
}

/// [`MoveCtx`] implementation for `-O0` parallel-move resolution.
pub(crate) struct O0MoveCtx<'a, 'e, 's> {
    pub(crate) env: &'e MachineEnv,
    pub(crate) alias_masks: &'a [PRegSet],
    pub(crate) has_aliases: bool,
    pub(crate) slots: &'a mut SlotAlloc<'e, 's>,
    pub(crate) protected: PRegSet,
    pub(crate) overflowed: bool,
}

impl MoveCtx for O0MoveCtx<'_, '_, '_> {
    fn free_reg(&mut self, class: RegClass, exclude: &PRegSet) -> Option<PReg> {
        let c = self.env.class(class);
        let forbid = exclude.union(self.protected);
        for &r in &c.scratch {
            if !self.alias_masks[r.index()].intersects(&forbid) {
                return Some(r);
            }
        }
        for &r in &c.preferred_caller_saved {
            if !self.alias_masks[r.index()].intersects(&forbid) {
                return Some(r);
            }
        }
        c.non_preferred_callee_saved
            .iter()
            .find(|&&r| !self.alias_masks[r.index()].intersects(&forbid))
            .copied()
    }

    fn emergency_slot(&mut self, class: RegClass, idx: usize) -> SpillSlot {
        match self.slots.emergency_slot(class, idx) {
            Some(s) => s,
            None => {
                self.overflowed = true;
                SpillSlot(0)
            }
        }
    }

    fn victim_reg(&self, class: RegClass) -> PReg {
        let c = self.env.class(class);
        c.preferred_caller_saved
            .first()
            .or(c.non_preferred_callee_saved.first())
            .copied()
            .unwrap_or(PReg(0))
    }

    fn victim_save(&self, reg: PReg, default: RegClass) -> (PReg, RegClass) {
        env::victim_save_for(self.env, self.alias_masks, self.has_aliases, reg, default)
    }

    fn alias_mask(&self, p: PReg) -> PRegSet {
        self.alias_masks[p.index()]
    }
}
