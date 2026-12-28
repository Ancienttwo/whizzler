//! SVE/SVE2 machine emission, scalable stack-frame layout (`addvl`/`addpl`),
//! SVE PCS callee-saves (`z8..=z23`, `p4..=p15`), DWARF `VG` (`46`) unwind
//! expressions, and [`wz_ir::sve::SveOpCode`] instruction dispatch.
//!
//! # macOS Apple Silicon Safety
//! Non-streaming SVE traps with `SIGILL` on Apple Silicon (M1–M5). Callers must
//! validate the target with [`ensure_sve_target_allowed`] before emitting SVE
//! machine code; `Os::MacOs` always fails closed.

#[path = "emit_sve_ext.rs"]
mod ext;

use wz_ir::sve::{
    SVE_FLAG_LANE, SVE_FLAG_REVERSED, SVE_FLAG_ROUNDING, SVE_FLAG_SATURATING, SVE_FLAG_SCALAR,
    SVE_FLAG_SIGNED, SVE_FLAG_TOP, SVE_FLAG_WIDE, SveData, SveOpCode,
};
use wz_ir::{PRED_MERGING, PRED_ZEROING};
use wz_obj::CfiOp;
use wz_regalloc::{AllocOutput, Edit, PReg, RegClass};
use wz_target::Os;

use crate::CodegenError;
use crate::enc::sve::{self, PRegSve, SvePredMode, SveSize, ZReg};
use crate::enc::{A64Inst, AddSubOp, Extend, Gpr, Shift, Size, encode, materialize_imm64};
use crate::frame::FrameLayout;
use crate::isel::sve::{SveVInst, resolve_sve_emit_regs};
use crate::regs::{CSR_SVE_P, CSR_SVE_Z, pp, preg, pz, zreg};

/// AArch64 DWARF register number for the SVE Vector Granule (`VG = VL / 8`).
pub const DW_REG_VG: u16 = 46;
/// First AArch64 DWARF register number for SVE predicate registers (`p0..=p15` = `48..=63`).
pub const DW_REG_P_BASE: u16 = 48;
/// First AArch64 DWARF register number for SVE Z registers (`z0..=z31` = `96..=127`).
pub const DW_REG_Z_BASE: u16 = 96;

// DWARF expression opcodes used in `DefCfaExpression` / `Expression`.
const DW_OP_CONSTS: u8 = 0x11;
const DW_OP_MUL: u8 = 0x1e;
const DW_OP_PLUS: u8 = 0x22;
const DW_OP_BREG29: u8 = 0x8d; // `x29 + sleb128`
const DW_OP_BREG31: u8 = 0x8f; // `sp + sleb128`
const DW_OP_BREGX: u8 = 0x92; // `reg(uleb128) + sleb128`

/// Fails closed when emitting non-streaming SVE on Apple Silicon (`Os::MacOs`).
#[inline]
pub fn ensure_sve_target_allowed(os: Os) -> Result<(), CodegenError> {
    if os == Os::MacOs {
        return Err(CodegenError::unsupported(
            "non-streaming SVE on macOS Apple Silicon (target_os = \"macos\")",
        ));
    }
    Ok(())
}

/// Appends a signed LEB128 integer to `out`.
pub fn push_sleb128(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7f) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Appends an unsigned LEB128 integer to `out`.
pub fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let byte = (val & 0x7f) as u8;
        val >>= 7;
        if val == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Scalable portion of an AArch64 SVE stack frame.
///
/// Layout below the fixed GPR/FPR callee-save area (relative to `fp` = `CFA - 16`):
/// - Fixed GPR/FPR CSRs occupy `[fp - csr_fixed, fp)`.
/// - SVE PCS callee-saved Z registers (`saved_z`) occupy `saved_z.len() * VL` bytes.
/// - SVE PCS callee-saved P registers (`saved_p`) + P spill slots occupy `p_bank_pl_units * PL` bytes.
/// - Z spill slots occupy `z_spill_vl_units * VL` bytes.
/// - Total scalable stack allocation `total_vl_units * VL` is always a whole number of
///   `VL` units (`>= 16B` multiple), guaranteeing 16-byte SP alignment for all SVE VLs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SveFrameLayout {
    /// SVE PCS callee-saved Z register numbers (`z8..=z23`) clobbered by this function.
    pub saved_z: Vec<u8>,
    /// SVE PCS callee-saved P register numbers (`p4..=p15`) clobbered by this function.
    pub saved_p: Vec<u8>,
    /// Scalable Z-bank spill units requested by `wz-regalloc` (`1 × VL` each).
    pub z_spill_vl_units: u32,
    /// Scalable P-bank spill units requested by `wz-regalloc` (`1 × PL` each).
    pub p_spill_pl_units: u32,
    /// Scalable IR stack-slot reservation in `VL` units.
    pub scalable_slot_vl_units: u32,
    /// Total scalable stack reservation in `VL` units (always 16-byte aligned).
    pub total_vl_units: u32,
}

impl SveFrameLayout {
    /// Computes the scalable SVE frame layout from register allocation output.
    pub fn compute(alloc: &AllocOutput) -> Self {
        Self::compute_with_slots(alloc, 0)
    }

    /// Computes the scalable SVE frame layout including `scalable_slot_vl_units` of
    /// scalable IR `StackSlot`s.
    pub fn compute_with_slots(alloc: &AllocOutput, scalable_slot_vl_units: u32) -> Self {
        let cs = alloc.clobbered_callee_saved;
        let saved_z: Vec<u8> = CSR_SVE_Z
            .iter()
            .copied()
            .filter(|&r| cs.contains(pz(r)))
            .collect();
        let saved_p: Vec<u8> = CSR_SVE_P
            .iter()
            .copied()
            .filter(|&r| cs.contains(pp(r)))
            .collect();

        let mut z_spill_vl_units = alloc.spill_slots.scalable_z_units;
        let mut p_spill_pl_units = alloc.spill_slots.scalable_p_units;
        for slot in &alloc.spill_slots.slots {
            match slot.class {
                RegClass::ScalableVec => {
                    let end = u32::try_from(slot.offset)
                        .unwrap_or(0)
                        .saturating_add(slot.size);
                    z_spill_vl_units = z_spill_vl_units.max(end);
                }
                RegClass::Predicate => {
                    let end = u32::try_from(slot.offset)
                        .unwrap_or(0)
                        .saturating_add(slot.size);
                    p_spill_pl_units = p_spill_pl_units.max(end);
                }
                _ => {}
            }
        }

        let p_vl_units = if scalable_slot_vl_units == 0 {
            (saved_p.len() as u32)
                .saturating_add(p_spill_pl_units)
                .div_ceil(8)
        } else {
            p_spill_pl_units
                .div_ceil(8)
                .saturating_add((saved_p.len() as u32).div_ceil(8))
        };
        let total_vl_units = (saved_z.len() as u32)
            .saturating_add(z_spill_vl_units)
            .saturating_add(scalable_slot_vl_units)
            .saturating_add(p_vl_units);

        Self {
            saved_z,
            saved_p,
            z_spill_vl_units,
            p_spill_pl_units,
            scalable_slot_vl_units,
            total_vl_units,
        }
    }

    /// Returns the starting `VL` offset above the scalable-area base for scalable IR stack slots.
    #[inline]
    pub const fn scalable_slot_base_vl(&self) -> u32 {
        self.z_spill_vl_units + self.p_spill_pl_units.div_ceil(8)
    }

    /// Returns `true` if this function has any scalable SVE callee-saves or spill slots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_vl_units == 0
    }

    /// Returns the `VL`-scaled offset from the scalable-area base (`sp` after `addvl`)
    /// for Z spill slot `slot_vl_offset`.
    #[inline]
    pub const fn z_spill_vl_offset(&self, slot_vl_offset: u32) -> i32 {
        slot_vl_offset as i32
    }

    /// Returns the `PL`-scaled offset from the scalable-area base (`sp` after `addvl`)
    /// for P spill slot `slot_pl_offset` (placed immediately above the Z spill area).
    #[inline]
    pub const fn p_spill_pl_offset(&self, slot_pl_offset: u32) -> i32 {
        (self.z_spill_vl_units * 8 + slot_pl_offset) as i32
    }

    /// Emits `addvl sp, sp, #-N` (chaining chunks of `-32` if `total_vl_units > 32`)
    /// followed by SVE PCS callee-save stores (`str zK` / `str pK`).
    pub fn emit_prologue(&self, out: &mut Vec<u32>) {
        if self.total_vl_units == 0 {
            return;
        }
        emit_addvl_sp(out, -(self.total_vl_units as i32));

        // Save callee-saved Z registers at the top of the scalable region:
        // `[sp, #(total_vl_units - 1 - idx), mul vl]`.
        for (idx, &z_num) in self.saved_z.iter().enumerate() {
            let vl_off = (self.total_vl_units - 1 - idx as u32) as i32;
            emit_sve_str_z_offset(out, ZReg::new(z_num), Gpr::SP, vl_off);
        }

        // Save callee-saved P registers immediately below the saved Z registers:
        // `[sp, #(8 * (total_vl_units - saved_z.len()) - 1 - idx), mul vl]`.
        let p_top_pl = 8 * (self.total_vl_units - self.saved_z.len() as u32);
        for (idx, &p_num) in self.saved_p.iter().enumerate() {
            let pl_off = (p_top_pl - 1 - idx as u32) as i32;
            emit_sve_str_p_offset(out, PRegSve::new(p_num), Gpr::SP, pl_off);
        }
    }

    /// Emits SVE PCS callee-save reloads (`ldr pK` / `ldr zK`) followed by `addvl sp, sp, #+N`.
    pub fn emit_epilogue(&self, out: &mut Vec<u32>) {
        if self.total_vl_units == 0 {
            return;
        }
        let p_top_pl = 8 * (self.total_vl_units - self.saved_z.len() as u32);
        for (idx, &p_num) in self.saved_p.iter().enumerate().rev() {
            let pl_off = (p_top_pl - 1 - idx as u32) as i32;
            emit_sve_ldr_p_offset(out, PRegSve::new(p_num), Gpr::SP, pl_off);
        }
        for (idx, &z_num) in self.saved_z.iter().enumerate().rev() {
            let vl_off = (self.total_vl_units - 1 - idx as u32) as i32;
            emit_sve_ldr_z_offset(out, ZReg::new(z_num), Gpr::SP, vl_off);
        }
        emit_addvl_sp(out, self.total_vl_units as i32);
    }

    /// Builds a DWARF `DW_CFA_def_cfa_expression` describing
    /// `CFA = base_reg + fixed_bytes + (8 * total_vl_units) * VG`.
    ///
    /// Pass `use_fp = false` for `sp`-based CFA or `use_fp = true` for `x29`-based CFA.
    pub fn cfa_expression(&self, use_fp: bool, fixed_bytes: i64) -> CfiOp {
        let mut expr = Vec::with_capacity(16);
        expr.push(if use_fp { DW_OP_BREG29 } else { DW_OP_BREG31 });
        push_sleb128(&mut expr, fixed_bytes);
        if self.total_vl_units > 0 {
            expr.push(DW_OP_BREGX);
            push_uleb128(&mut expr, u64::from(DW_REG_VG));
            push_sleb128(&mut expr, 0);
            expr.push(DW_OP_CONSTS);
            push_sleb128(&mut expr, 8 * i64::from(self.total_vl_units));
            expr.push(DW_OP_MUL);
            expr.push(DW_OP_PLUS);
        }
        CfiOp::DefCfaExpression(expr)
    }

    /// Builds DWARF `DW_CFA_expression` unwind ops for all saved SVE Z (`96..=127`)
    /// and P (`48..=63`) callee-saved registers relative to `CFA`.
    ///
    /// `fixed_cfa_to_sve_top` is the positive byte distance from `CFA` down to the top
    /// of the scalable region (e.g. `16 + csr_fixed_bytes` in a framed function).
    pub fn callee_save_cfi_ops(&self, fixed_cfa_to_sve_top: i64) -> Vec<CfiOp> {
        let mut ops = Vec::with_capacity(self.saved_z.len() + self.saved_p.len());
        for (idx, &z_num) in self.saved_z.iter().enumerate() {
            let vg_neg_mult = -8 * (idx as i64 + 1);
            ops.push(CfiOp::Expression {
                reg: DW_REG_Z_BASE + u16::from(z_num),
                expr: build_cfa_vg_offset_expr(-fixed_cfa_to_sve_top, vg_neg_mult),
            });
        }
        let z_vg = 8 * (self.saved_z.len() as i64);
        for (idx, &p_num) in self.saved_p.iter().enumerate() {
            let vg_neg_mult = -(z_vg + idx as i64 + 1);
            ops.push(CfiOp::Expression {
                reg: DW_REG_P_BASE + u16::from(p_num),
                expr: build_cfa_vg_offset_expr(-fixed_cfa_to_sve_top, vg_neg_mult),
            });
        }
        ops
    }
}

/// Builds a DWARF expression (evaluated with `[CFA]` on top of stack) computing
/// `CFA + fixed_delta + vg_mult * VG`.
pub fn build_cfa_vg_offset_expr(fixed_delta: i64, vg_mult: i64) -> Vec<u8> {
    let mut expr = Vec::with_capacity(16);
    if fixed_delta != 0 {
        expr.push(DW_OP_CONSTS);
        push_sleb128(&mut expr, fixed_delta);
        expr.push(DW_OP_PLUS);
    }
    if vg_mult != 0 {
        expr.push(DW_OP_BREGX);
        push_uleb128(&mut expr, u64::from(DW_REG_VG));
        push_sleb128(&mut expr, 0);
        expr.push(DW_OP_CONSTS);
        push_sleb128(&mut expr, vg_mult);
        expr.push(DW_OP_MUL);
        expr.push(DW_OP_PLUS);
    }
    expr
}

/// Emits one or more `addvl sp, sp, #chunk` instructions to adjust `sp` by `vl_delta * VL`.
pub fn emit_addvl_sp(out: &mut Vec<u32>, mut vl_delta: i32) {
    while vl_delta != 0 {
        let step = vl_delta.clamp(-32, 31) as i8;
        out.push(sve::addvl(Gpr::SP, Gpr::SP, step));
        vl_delta -= i32::from(step);
    }
}

/// Emits one or more `addpl sp, sp, #chunk` instructions to adjust `sp` by `pl_delta * PL`.
pub fn emit_addpl_sp(out: &mut Vec<u32>, mut pl_delta: i32) {
    while pl_delta != 0 {
        let step = pl_delta.clamp(-32, 31) as i8;
        out.push(sve::addpl(Gpr::SP, Gpr::SP, step));
        pl_delta -= i32::from(step);
    }
}

/// Computes `x17 = base + vl_off * VL` when `vl_off` exceeds `ldr/str` signed 9-bit range.
fn materialize_vl_base(out: &mut Vec<u32>, base: Gpr, vl_off: i32) -> (Gpr, i16) {
    if (-256..=255).contains(&vl_off) {
        return (base, vl_off as i16);
    }
    if base != Gpr::IP1 {
        // Emit `mov x17, base` (`add x17, base, #0`) then `addvl x17, x17, #step`.
        out.push(encode(&A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: Gpr::IP1,
            rn: base,
            imm12: 0,
            lsl12: false,
        }));
    }
    let mut rem = vl_off;
    while !(-256..=255).contains(&rem) {
        let step = rem.clamp(-32, 31) as i8;
        out.push(sve::addvl(Gpr::IP1, Gpr::IP1, step));
        rem -= i32::from(step);
    }
    (Gpr::IP1, rem as i16)
}

/// Computes `x17 = base + pl_off * PL` when `pl_off` exceeds `ldr/str` signed 9-bit range.
fn materialize_pl_base(out: &mut Vec<u32>, base: Gpr, pl_off: i32) -> (Gpr, i16) {
    if (-256..=255).contains(&pl_off) {
        return (base, pl_off as i16);
    }
    if base != Gpr::IP1 {
        out.push(encode(&A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: Gpr::IP1,
            rn: base,
            imm12: 0,
            lsl12: false,
        }));
    }
    let mut rem = pl_off;
    while !(-256..=255).contains(&rem) {
        let step = rem.clamp(-32, 31) as i8;
        out.push(sve::addpl(Gpr::IP1, Gpr::IP1, step));
        rem -= i32::from(step);
    }
    (Gpr::IP1, rem as i16)
}

/// Emits `str zt, [base, #vl_off, mul vl]` (using `x17` if `vl_off` exceeds `-256..=255`).
pub fn emit_sve_str_z_offset(out: &mut Vec<u32>, zt: ZReg, base: Gpr, vl_off: i32) {
    let (b, imm9) = materialize_vl_base(out, base, vl_off);
    out.push(sve::str_z(zt, b, imm9));
}

/// Emits `ldr zt, [base, #vl_off, mul vl]` (using `x17` if `vl_off` exceeds `-256..=255`).
pub fn emit_sve_ldr_z_offset(out: &mut Vec<u32>, zt: ZReg, base: Gpr, vl_off: i32) {
    let (b, imm9) = materialize_vl_base(out, base, vl_off);
    out.push(sve::ldr_z(zt, b, imm9));
}

/// Emits `str pt, [base, #pl_off, mul vl]` (using `x17` if `pl_off` exceeds `-256..=255`).
pub fn emit_sve_str_p_offset(out: &mut Vec<u32>, pt: PRegSve, base: Gpr, pl_off: i32) {
    let (b, imm9) = materialize_pl_base(out, base, pl_off);
    out.push(sve::str_p(pt, b, imm9));
}

/// Emits `ldr pt, [base, #pl_off, mul vl]` (using `x17` if `pl_off` exceeds `-256..=255`).
pub fn emit_sve_ldr_p_offset(out: &mut Vec<u32>, pt: PRegSve, base: Gpr, pl_off: i32) {
    let (b, imm9) = materialize_pl_base(out, base, pl_off);
    out.push(sve::ldr_p(pt, b, imm9));
}

/// Emits an SVE Z register-to-register move (`mov zd.d, zn.d` = `orr zd.d, zn.d, zn.d`).
#[inline]
pub fn emit_sve_move_z(out: &mut Vec<u32>, dst: ZReg, src: ZReg) {
    if dst != src {
        out.push(sve::mov_z(dst, src));
    }
}

/// Emits an SVE predicate register-to-register move (`mov pd.b, pn.b` = `orr pd.b, pn/z, pn.b, pn.b`).
#[inline]
pub fn emit_sve_move_p(out: &mut Vec<u32>, dst: PRegSve, src: PRegSve) {
    if dst != src {
        out.push(sve::mov_p(dst, src));
    }
}

/// Allocated physical register operands for emitting one [`SveOpCode`] instruction.
#[derive(Clone, Copy, Debug)]
pub struct SveEmitRegs {
    /// Element lane size (`.b`, `.h`, `.s`, `.d`).
    pub size: SveSize,
    /// Optional secondary/memory element size (for widening/narrowing loads, stores, converts).
    pub mem_size: SveSize,
    /// Destination Z register (or `z0` if unused).
    pub zd: ZReg,
    /// First source Z register.
    pub zn: ZReg,
    /// Second source Z register.
    pub zm: ZReg,
    /// Third source Z register (for ternary ops like `bsl`/`eor3`/`bcax`).
    pub zk: ZReg,
    /// Destination predicate register.
    pub pd: PRegSve,
    /// Governing predicate register (`p0..=p7` for most predicated ops).
    pub pg: PRegSve,
    /// First source predicate register.
    pub pn: PRegSve,
    /// Second source predicate register.
    pub pm: PRegSve,
    /// Destination GPR.
    pub xd: Gpr,
    /// First source GPR (base pointer or scalar operand).
    pub xn: Gpr,
    /// Second source GPR (index or scalar step).
    pub xm: Gpr,
    /// Whether scalar operands use 64-bit (`x`) width instead of 32-bit (`w`).
    pub scalar_64: bool,
}

impl Default for SveEmitRegs {
    fn default() -> Self {
        Self {
            size: SveSize::S,
            mem_size: SveSize::S,
            zd: ZReg::new(0),
            zn: ZReg::new(0),
            zm: ZReg::new(0),
            zk: ZReg::new(0),
            pd: PRegSve::new(0),
            pg: PRegSve::new(0),
            pn: PRegSve::new(0),
            pm: PRegSve::new(0),
            xd: Gpr::new(0),
            xn: Gpr::new(0),
            xm: Gpr::new(0),
            scalar_64: true,
        }
    }
}

/// Helper: emits `mov zd, zn` before a destructive 2-address SVE instruction if `zd != zn`.
#[inline]
fn prep_destructive_z(out: &mut Vec<u32>, zd: ZReg, zn: ZReg) {
    if zd != zn {
        out.push(sve::mov_z(zd, zn));
    }
}

/// Helper: prepares a destructive 2-address SVE binary instruction `op zd, pg/m, zd, zm`
/// without clobbering `zm` when `zd == zm && zd != zn` (uses reserved scratch `z31`).
#[inline]
fn prep_destructive_z2(out: &mut Vec<u32>, zd: ZReg, zn: ZReg, zm: ZReg) -> ZReg {
    if zd == zn {
        zm
    } else if zd == zm {
        let scratch = ZReg::new(31);
        out.push(sve::mov_z(scratch, zm));
        out.push(sve::mov_z(zd, zn));
        scratch
    } else {
        out.push(sve::mov_z(zd, zn));
        zm
    }
}

/// Emits A64 SVE/SVE2 machine code for one [`SveData`] operation.
///
/// Fails closed on `Os::MacOs` (Apple Silicon) and on unrecognized opcodes.
pub fn emit_sve_op(
    os: Os,
    out: &mut Vec<u32>,
    sve_data: &SveData,
    r: &SveEmitRegs,
) -> Result<(), CodegenError> {
    ensure_sve_target_allowed(os)?;
    let op = sve_data
        .opcode()
        .ok_or_else(|| CodegenError::unsupported(&format!("unknown SveOpCode {}", sve_data.op)))?;

    let signed = (sve_data.flags & SVE_FLAG_SIGNED) != 0;
    let sat = (sve_data.flags & SVE_FLAG_SATURATING) != 0;
    let rnd = (sve_data.flags & SVE_FLAG_ROUNDING) != 0;
    let top = (sve_data.flags & SVE_FLAG_TOP) != 0;
    let wide = (sve_data.flags & SVE_FLAG_WIDE) != 0;
    let lane_flag = (sve_data.flags & SVE_FLAG_LANE) != 0;
    let rev = (sve_data.flags & SVE_FLAG_REVERSED) != 0;
    let scalar = (sve_data.flags & SVE_FLAG_SCALAR) != 0;
    let mode = if sve_data.pred_mode == PRED_ZEROING {
        SvePredMode::Zeroing
    } else {
        SvePredMode::Merging
    };
    let imm = sve_data.imm;

    if lane_flag && ext::emit_sve_lane_op(op, sve_data.flags, imm, out, r) {
        return Ok(());
    }
    if ext::emit_sve_gather_scatter_prf(op, signed, imm, out, r) {
        return Ok(());
    }

    match op {
        // --- Predicates, FFR, VL, Count, Inc/Dec ---
        SveOpCode::Ptrue => out.push(sve::ptrue(r.size, r.pd, (imm & 0x1f) as u8, false)),
        SveOpCode::Pfalse => out.push(sve::pfalse(r.pd)),
        SveOpCode::PtestAny | SveOpCode::PtestFirst | SveOpCode::PtestLast => {
            out.push(sve::ptest(r.pg, r.pn));
            // Extract condition flag via `cset xd, <cond>`:
            // any = NE (Z==0), first = MI (N==1), last = LO (C==0).
            let cond = match op {
                SveOpCode::PtestAny => crate::enc::Cond::Ne,
                SveOpCode::PtestFirst => crate::enc::Cond::Mi,
                _ => crate::enc::Cond::Lo,
            };
            out.push(encode(&A64Inst::CondSelect {
                op: crate::enc::CondSelOp::Csinc,
                size: Size::W,
                rd: r.xd,
                rn: Gpr::ZR,
                rm: Gpr::ZR,
                cond: cond.invert(),
            }));
        }
        SveOpCode::Cntp => out.push(sve::cntp(r.size, r.xd, r.pg, r.pn)),
        SveOpCode::PAnd => out.push(sve::and_p(r.pd, r.pg, r.pn, r.pm, false)),
        SveOpCode::POrr => out.push(sve::orr_p(r.pd, r.pg, r.pn, r.pm, false)),
        SveOpCode::PEor => out.push(sve::eor_p(r.pd, r.pg, r.pn, r.pm, false)),
        SveOpCode::PBic => out.push(sve::bic_p(r.pd, r.pg, r.pn, r.pm, false)),
        SveOpCode::PNand => out.push(sve::nand_p(r.pd, r.pg, r.pn, r.pm, false)),
        SveOpCode::PNor => out.push(sve::nor_p(r.pd, r.pg, r.pn, r.pm, false)),
        SveOpCode::POrn => out.push(sve::orn_p(r.pd, r.pg, r.pn, r.pm, false)),
        SveOpCode::Brka => out.push(sve::brka(r.pd, r.pg, r.pn, mode, false)),
        SveOpCode::Brkb => out.push(sve::brkb(r.pd, r.pg, r.pn, mode, false)),
        SveOpCode::Brkn => {
            let (pg, pn) = ext::prep_destructive_p3(out, r.pd, r.pg, r.pn, r.pm);
            out.push(sve::brkn(r.pd, pg, pn, false));
        }
        SveOpCode::Brkpa => out.push(sve::brkpa(r.pd, r.pg, r.pn, r.pm, false)),
        SveOpCode::Brkpb => out.push(sve::brkpb(r.pd, r.pg, r.pn, r.pm, false)),
        SveOpCode::Pfirst => {
            let pg = ext::prep_destructive_p2(out, r.pd, r.pg, r.pn);
            out.push(sve::pfirst(r.pd, pg));
        }
        SveOpCode::Pnext => {
            let pg = ext::prep_destructive_p2(out, r.pd, r.pg, r.pn);
            out.push(sve::pnext(r.size, r.pd, pg));
        }
        SveOpCode::Punpklo => out.push(sve::punpklo(r.pd, r.pn)),
        SveOpCode::Punpkhi => out.push(sve::punpkhi(r.pd, r.pn)),
        SveOpCode::PRev => out.push(sve::rev_p(r.size, r.pd, r.pn)),
        SveOpCode::PTrn1 => out.push(sve::trn1_p(r.size, r.pd, r.pn, r.pm)),
        SveOpCode::PTrn2 => out.push(sve::trn2_p(r.size, r.pd, r.pn, r.pm)),
        SveOpCode::PUzp1 => out.push(sve::uzp1_p(r.size, r.pd, r.pn, r.pm)),
        SveOpCode::PUzp2 => out.push(sve::uzp2_p(r.size, r.pd, r.pn, r.pm)),
        SveOpCode::PZip1 => out.push(sve::zip1_p(r.size, r.pd, r.pn, r.pm)),
        SveOpCode::PZip2 => out.push(sve::zip2_p(r.size, r.pd, r.pn, r.pm)),
        SveOpCode::Rdffr => {
            if sve_data.pred_mode == PRED_ZEROING {
                out.push(sve::rdffr(r.pd, r.pg, false));
            } else {
                out.push(sve::rdffr_unpred(r.pd));
            }
        }
        SveOpCode::Setffr => out.push(sve::setffr()),
        SveOpCode::Wrffr => out.push(sve::wrffr(r.pn)),
        SveOpCode::ConvertFromSvbool | SveOpCode::ConvertToSvbool => {
            // Architectural no-op predicate view conversion (svbool_t and svbool{2,4,8}_t share P regs).
            emit_sve_move_p(out, r.pd, r.pn);
        }
        SveOpCode::Whilelt => out.push(sve::whilelt(r.size, r.scalar_64, r.pd, r.xn, r.xm)),
        SveOpCode::Whilele => out.push(sve::whilele(r.size, r.scalar_64, r.pd, r.xn, r.xm)),
        SveOpCode::Whilelo => out.push(sve::whilelo(r.size, r.scalar_64, r.pd, r.xn, r.xm)),
        SveOpCode::Whilels => out.push(sve::whilels(r.size, r.scalar_64, r.pd, r.xn, r.xm)),
        SveOpCode::Whilege => out.push(sve::whilege(r.size, r.scalar_64, r.pd, r.xn, r.xm)),
        SveOpCode::Whilegt => out.push(sve::whilegt(r.size, r.scalar_64, r.pd, r.xn, r.xm)),
        SveOpCode::Whilehi => out.push(sve::whilehi(r.size, r.scalar_64, r.pd, r.xn, r.xm)),
        SveOpCode::Whilehs => out.push(sve::whilehs(r.size, r.scalar_64, r.pd, r.xn, r.xm)),
        SveOpCode::Whilerw => out.push(sve::whilerw(r.size, r.pd, r.xn, r.xm)),
        SveOpCode::Whilewr => out.push(sve::whilewr(r.size, r.pd, r.xn, r.xm)),
        SveOpCode::Cntb => {
            out.push(sve::cnt_elem(SveSize::B, r.xd, (imm & 0x1f) as u8, 1));
        }
        SveOpCode::Cnth => {
            out.push(sve::cnt_elem(SveSize::H, r.xd, (imm & 0x1f) as u8, 1));
        }
        SveOpCode::Cntw => {
            out.push(sve::cnt_elem(SveSize::S, r.xd, (imm & 0x1f) as u8, 1));
        }
        SveOpCode::Cntd => {
            out.push(sve::cnt_elem(SveSize::D, r.xd, (imm & 0x1f) as u8, 1));
        }
        SveOpCode::Sqinc | SveOpCode::Sqdec | SveOpCode::Uqinc | SveOpCode::Uqdec => {
            let is_signed = matches!(op, SveOpCode::Sqinc | SveOpCode::Sqdec);
            let is_dec = matches!(op, SveOpCode::Sqdec | SveOpCode::Uqdec);
            let pat = (imm & 0x1f) as u8;
            let mul = (((imm >> 8) & 0x1f).clamp(1, 16)) as u8;
            if scalar {
                out.push(sve::sat_incdec_scalar(
                    r.size, is_signed, is_dec, r.scalar_64, r.xd, pat, mul,
                ));
            } else {
                prep_destructive_z(out, r.zd, r.zn);
                out.push(sve::sat_incdec_vec(r.size, is_signed, is_dec, r.zd, pat, mul));
            }
        }
        SveOpCode::Sqincp | SveOpCode::Sqdecp | SveOpCode::Uqincp | SveOpCode::Uqdecp => {
            let is_signed = matches!(op, SveOpCode::Sqincp | SveOpCode::Sqdecp);
            let is_dec = matches!(op, SveOpCode::Sqdecp | SveOpCode::Uqdecp);
            if scalar {
                out.push(sve::sat_incdecp_scalar(
                    r.size, is_signed, is_dec, r.scalar_64, r.xd, r.pg,
                ));
            } else {
                prep_destructive_z(out, r.zd, r.zn);
                out.push(sve::sat_incdecp_vec(r.size, is_signed, is_dec, r.zd, r.pg));
            }
        }

        // --- Memory & Prefetch ---
        SveOpCode::Ld1 => {
            out.push(sve::ld1_imm(r.mem_size, r.size, signed, r.zd, r.pg, r.xn, imm as i8));
        }
        SveOpCode::Ldff1 => {
            out.push(sve::ldff1_reg(r.mem_size, r.size, signed, r.zd, r.pg, r.xn, Gpr::ZR));
        }
        SveOpCode::Ldnf1 => {
            out.push(sve::ldnf1_imm(r.mem_size, r.size, signed, r.zd, r.pg, r.xn, imm as i8));
        }
        SveOpCode::Ldnt1 => {
            out.push(sve::ldnt1_imm(r.size, r.zd, r.pg, r.xn, imm as i8));
        }
        SveOpCode::Ld1rq => out.push(sve::ld1rq_imm(r.size, r.zd, r.pg, r.xn, imm as i8)),
        SveOpCode::Ld1ro => out.push(sve::ld1ro_imm(r.size, r.zd, r.pg, r.xn, imm as i8)),
        SveOpCode::Ld2 => out.push(sve::ld_struct_imm(2, r.size, r.zd, r.pg, r.xn, imm as i8)),
        SveOpCode::Ld3 => out.push(sve::ld_struct_imm(3, r.size, r.zd, r.pg, r.xn, imm as i8)),
        SveOpCode::Ld4 => out.push(sve::ld_struct_imm(4, r.size, r.zd, r.pg, r.xn, imm as i8)),
        SveOpCode::St1 => out.push(sve::st1_imm(r.mem_size, r.size, r.zn, r.pg, r.xn, imm as i8)),
        SveOpCode::Stnt1 => out.push(sve::stnt1_imm(r.size, r.zn, r.pg, r.xn, imm as i8)),
        SveOpCode::St2 => out.push(sve::st_struct_imm(2, r.size, r.zn, r.pg, r.xn, imm as i8)),
        SveOpCode::St3 => out.push(sve::st_struct_imm(3, r.size, r.zn, r.pg, r.xn, imm as i8)),
        SveOpCode::St4 => out.push(sve::st_struct_imm(4, r.size, r.zn, r.pg, r.xn, imm as i8)),
        SveOpCode::Ld1Gather
        | SveOpCode::Ld1GatherIndex
        | SveOpCode::Ld1GatherScalarOffset
        | SveOpCode::Ld1GatherSxtw
        | SveOpCode::Ld1GatherSxtwIndex
        | SveOpCode::Ld1GatherUxtw
        | SveOpCode::Ld1GatherUxtwIndex
        | SveOpCode::Ldff1Gather
        | SveOpCode::Ldff1GatherIndex
        | SveOpCode::Ldff1GatherScalarOffset
        | SveOpCode::Ldff1GatherSxtw
        | SveOpCode::Ldff1GatherSxtwIndex
        | SveOpCode::Ldff1GatherUxtw
        | SveOpCode::Ldff1GatherUxtwIndex
        | SveOpCode::Ldnt1Gather
        | SveOpCode::Ldnt1GatherIndex
        | SveOpCode::Ldnt1GatherScalarOffset
        | SveOpCode::Ldnt1GatherUxtw
        | SveOpCode::St1Scatter
        | SveOpCode::St1ScatterIndex
        | SveOpCode::St1ScatterScalarOffset
        | SveOpCode::St1ScatterSxtw
        | SveOpCode::St1ScatterSxtwIndex
        | SveOpCode::St1ScatterUxtw
        | SveOpCode::St1ScatterUxtwIndex
        | SveOpCode::Stnt1Scatter
        | SveOpCode::Stnt1ScatterIndex
        | SveOpCode::Stnt1ScatterScalarOffset
        | SveOpCode::Stnt1ScatterUxtw
        | SveOpCode::Prf
        | SveOpCode::PrfGatherIndex
        | SveOpCode::PrfGatherScalarOffset
        | SveOpCode::PrfGatherSxtwIndex
        | SveOpCode::PrfGatherUxtwIndex => unreachable!("handled by emit_sve_gather_scatter_prf"),

        // --- Integer Arithmetic, Logic, Shift, Compare, Reduce, Dot/MM ---
        SveOpCode::Add => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::add_m(r.size, r.zd, r.pg, zm));
            } else {
                out.push(sve::add_u(r.size, r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Sub => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(if rev {
                    sve::subr_m(r.size, r.zd, r.pg, zm)
                } else {
                    sve::sub_m(r.size, r.zd, r.pg, zm)
                });
            } else {
                out.push(sve::sub_u(r.size, r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Mul => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::mul_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Mulh => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(if signed {
                sve::smulh_m(r.size, r.zd, r.pg, zm)
            } else {
                sve::umulh_m(r.size, r.zd, r.pg, zm)
            });
        }
        SveOpCode::Mla => out.push(sve::mla_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Mls => out.push(sve::mls_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Mad => out.push(sve::mad_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Msb => out.push(sve::msb_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Div => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(match (signed, rev) {
                (true, false) => sve::sdiv_m(r.size, r.zd, r.pg, zm),
                (false, false) => sve::udiv_m(r.size, r.zd, r.pg, zm),
                (true, true) => sve::sdivr_m(r.size, r.zd, r.pg, zm),
                (false, true) => sve::udivr_m(r.size, r.zd, r.pg, zm),
            });
        }
        SveOpCode::Abs => out.push(sve::abs_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Neg => out.push(sve::neg_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Not => out.push(sve::not_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Cnot => out.push(sve::cnot_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Cls => out.push(sve::cls_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Clz => out.push(sve::clz_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Cnt => out.push(sve::cnt_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Rbit => out.push(sve::rbit_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::And => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::and_m(r.size, r.zd, r.pg, zm));
            } else {
                out.push(sve::and_u(r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Orr => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::orr_m(r.size, r.zd, r.pg, zm));
            } else {
                out.push(sve::orr_u(r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Eor => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::eor_m(r.size, r.zd, r.pg, zm));
            } else {
                out.push(sve::eor_u(r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Bic => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::bic_m(r.size, r.zd, r.pg, zm));
            } else {
                out.push(sve::bic_u(r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Min => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(if signed {
                sve::smin_m(r.size, r.zd, r.pg, zm)
            } else {
                sve::umin_m(r.size, r.zd, r.pg, zm)
            });
        }
        SveOpCode::Max => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(if signed {
                sve::smax_m(r.size, r.zd, r.pg, zm)
            } else {
                sve::umax_m(r.size, r.zd, r.pg, zm)
            });
        }
        SveOpCode::Abd => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(if signed {
                sve::sabd_m(r.size, r.zd, r.pg, zm)
            } else {
                sve::uabd_m(r.size, r.zd, r.pg, zm)
            });
        }
        SveOpCode::Lsl => {
            if scalar {
                prep_destructive_z(out, r.zd, r.zn);
                out.push(sve::lsl_imm_m(r.size, r.zd, r.pg, (imm as u8).min(r.size.bits() as u8 - 1)));
            } else {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(if wide {
                    sve::lsl_wide_m(r.size, r.zd, r.pg, zm)
                } else {
                    sve::lsl_m(r.size, r.zd, r.pg, zm)
                });
            }
        }
        SveOpCode::Lsr => {
            if scalar {
                prep_destructive_z(out, r.zd, r.zn);
                out.push(sve::lsr_imm_m(r.size, r.zd, r.pg, (imm as u8).clamp(1, r.size.bits() as u8)));
            } else {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(if wide {
                    sve::lsr_wide_m(r.size, r.zd, r.pg, zm)
                } else {
                    sve::lsr_m(r.size, r.zd, r.pg, zm)
                });
            }
        }
        SveOpCode::Asr => {
            if scalar {
                prep_destructive_z(out, r.zd, r.zn);
                out.push(sve::asr_imm_m(r.size, r.zd, r.pg, (imm as u8).clamp(1, r.size.bits() as u8)));
            } else {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(if wide {
                    sve::asr_wide_m(r.size, r.zd, r.pg, zm)
                } else {
                    sve::asr_m(r.size, r.zd, r.pg, zm)
                });
            }
        }
        SveOpCode::Asrd => {
            prep_destructive_z(out, r.zd, r.zn);
            out.push(sve::asrd_imm_m(
                r.size,
                r.zd,
                r.pg,
                (imm as u8).clamp(1, r.size.bits() as u8),
            ));
        }
        SveOpCode::Sqadd => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::sqadd_m(r.size, r.zd, r.pg, zm));
            } else {
                out.push(sve::sqadd_u(r.size, r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Uqadd => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::uqadd_m(r.size, r.zd, r.pg, zm));
            } else {
                out.push(sve::uqadd_u(r.size, r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Sqsub => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(if rev {
                    sve::sqsubr_m(r.size, r.zd, r.pg, zm)
                } else {
                    sve::sqsub_m(r.size, r.zd, r.pg, zm)
                });
            } else {
                out.push(sve::sqsub_u(r.size, r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Uqsub => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(if rev {
                    sve::uqsubr_m(r.size, r.zd, r.pg, zm)
                } else {
                    sve::uqsub_m(r.size, r.zd, r.pg, zm)
                });
            } else {
                out.push(sve::uqsub_u(r.size, r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Suqadd => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::suqadd_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Usqadd => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::usqadd_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Sxtb => out.push(sve::sxtb_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Sxth => out.push(sve::sxth_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Sxtw => out.push(sve::sxtw_m(r.zd, r.pg, r.zn)),
        SveOpCode::Uxtb => out.push(sve::uxtb_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Uxth => out.push(sve::uxth_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Uxtw => out.push(sve::uxtw_m(r.zd, r.pg, r.zn)),
        SveOpCode::Cmpeq => out.push(sve::cmpeq(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Cmpne => out.push(sve::cmpne(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Cmpgt => out.push(sve::cmpgt(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Cmpge => out.push(sve::cmpge(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Cmplt => out.push(sve::cmpgt(r.size, r.pd, r.pg, r.zm, r.zn)),
        SveOpCode::Cmple => out.push(sve::cmpge(r.size, r.pd, r.pg, r.zm, r.zn)),
        SveOpCode::Cmphi => out.push(sve::cmphi(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Cmphs => out.push(sve::cmphs(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Cmplo => out.push(sve::cmphi(r.size, r.pd, r.pg, r.zm, r.zn)),
        SveOpCode::Cmpls => out.push(sve::cmphs(r.size, r.pd, r.pg, r.zm, r.zn)),
        SveOpCode::Addv => out.push(if signed {
            sve::saddv(r.size, r.zd, r.pg, r.zn)
        } else {
            sve::uaddv(r.size, r.zd, r.pg, r.zn)
        }),
        SveOpCode::Minv => out.push(if signed {
            sve::sminv(r.size, r.zd, r.pg, r.zn)
        } else {
            sve::uminv(r.size, r.zd, r.pg, r.zn)
        }),
        SveOpCode::Maxv => out.push(if signed {
            sve::smaxv(r.size, r.zd, r.pg, r.zn)
        } else {
            sve::umaxv(r.size, r.zd, r.pg, r.zn)
        }),
        SveOpCode::Andv => out.push(sve::andv(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Orv => out.push(sve::orv(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Eorv => out.push(sve::eorv(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Sdot => out.push(sve::sdot(r.size == SveSize::D, r.zd, r.zn, r.zm)),
        SveOpCode::Udot => out.push(sve::udot(r.size == SveSize::D, r.zd, r.zn, r.zm)),
        SveOpCode::Usdot => out.push(sve::usdot(r.zd, r.zn, r.zm)),
        SveOpCode::Sudot => out.push(sve::sudot_lane_s(r.zd, r.zn, r.zm, (imm & 3) as u8)),
        SveOpCode::Smmla => out.push(sve::smmla(r.zd, r.zn, r.zm)),
        SveOpCode::Ummla => out.push(sve::ummla(r.zd, r.zn, r.zm)),
        SveOpCode::Usmmla => out.push(sve::usmmla(r.zd, r.zn, r.zm)),
        SveOpCode::Adr => out.push(sve::adr(r.size == SveSize::D, r.zd, r.zn, r.zm, (imm & 3) as u8)),
        SveOpCode::Index => out.push(sve::index_rr(r.size, r.zd, r.xn, r.xm)),
        SveOpCode::Dup => out.push(sve::cpy_r(r.size, r.zd, r.pg, r.xn)),
        SveOpCode::DupX => out.push(sve::dup_r(r.size, r.zd, r.xn)),
        SveOpCode::DupqLane => out.push(sve::dup_z_lane(r.size, r.zd, r.zn, (imm & 0xf) as u8)),

        // --- Floating-Point ---
        SveOpCode::Fadd => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::fadd_m(r.size, r.zd, r.pg, zm));
            } else {
                out.push(sve::fadd_u(r.size, r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Fsub => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(if rev {
                    sve::fsubr_m(r.size, r.zd, r.pg, zm)
                } else {
                    sve::fsub_m(r.size, r.zd, r.pg, zm)
                });
            } else {
                out.push(sve::fsub_u(r.size, r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Fmul => {
            if sve_data.pred_mode == PRED_MERGING {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::fmul_m(r.size, r.zd, r.pg, zm));
            } else {
                out.push(sve::fmul_u(r.size, r.zd, r.zn, r.zm));
            }
        }
        SveOpCode::Fmulx => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fmulx_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fdiv => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(if rev {
                sve::fdivr_m(r.size, r.zd, r.pg, zm)
            } else {
                sve::fdiv_m(r.size, r.zd, r.pg, zm)
            });
        }
        SveOpCode::Fmin => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fmin_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fmax => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fmax_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fminnm => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fminnm_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fmaxnm => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fmaxnm_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fabd => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fabd_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fscale => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fscale_m(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fabs => out.push(sve::fabs_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Fneg => out.push(sve::fneg_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Fsqrt => out.push(sve::fsqrt_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Frecpe => out.push(sve::frecpe(r.size, r.zd, r.zn)),
        SveOpCode::Frecps => out.push(sve::frecps(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Frecpx => out.push(sve::frecpx_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Frsqrte => out.push(sve::frsqrte(r.size, r.zd, r.zn)),
        SveOpCode::Frsqrts => out.push(sve::frsqrts(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Fexpa => out.push(sve::fexpa(r.size, r.zd, r.zn)),
        SveOpCode::Ftmad => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::ftmad(r.size, r.zd, zm, (imm & 7) as u8));
        }
        SveOpCode::Ftsmul => out.push(sve::ftsmul(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Ftssel => out.push(sve::ftssel(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Fmla => out.push(sve::fmla_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Fmls => out.push(sve::fmls_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Fnmla => out.push(sve::fnmla_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Fnmls => out.push(sve::fnmls_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Fmad => out.push(sve::fmad_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Fmsb => out.push(sve::fmsb_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Fnmad => out.push(sve::fnmad_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Fnmsb => out.push(sve::fnmsb_m(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Fcmpeq => out.push(sve::fcmeq(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Fcmpne => out.push(sve::fcmne(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Fcmpgt => out.push(sve::fcmgt(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Fcmpge => out.push(sve::fcmge(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Fcmpuo => out.push(sve::fcmuo(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Facge => out.push(sve::facge(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Facgt => out.push(sve::facgt(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Fadda => out.push(sve::fadda(r.size, r.zd, r.pg, r.zm)),
        SveOpCode::Faddv => out.push(sve::faddv(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Fminv => out.push(sve::fminv(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Fmaxv => out.push(sve::fmaxv(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Fminnmv => out.push(sve::fminnmv(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Fmaxnmv => out.push(sve::fmaxnmv(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Frinta => out.push(sve::frinta_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Frinti => out.push(sve::frinti_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Frintm => out.push(sve::frintm_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Frintn => out.push(sve::frintn_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Frintp => out.push(sve::frintp_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Frintx => out.push(sve::frintx_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Frintz => out.push(sve::frintz_m(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Fcvt
        | SveOpCode::Fcvtzs
        | SveOpCode::Fcvtzu
        | SveOpCode::Scvtf
        | SveOpCode::Ucvtf => ext::emit_sve_convert(op, imm, out, r),
        SveOpCode::Fcvtlt => out.push(sve::fcvtlt_f64_f32(r.zd, r.pg, r.zn)),
        SveOpCode::Fcvtnt => out.push(sve::fcvtnt_f32_f64(r.zd, r.pg, r.zn)),
        SveOpCode::Fcvtx => out.push(sve::fcvtx_f32_f64(r.zd, r.pg, r.zn)),
        SveOpCode::Fcvtxnt => out.push(sve::fcvtxnt_f32_f64(r.zd, r.pg, r.zn)),
        SveOpCode::Flogb => out.push(sve::flogb(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Fcadd => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fcadd(r.size, r.zd, r.pg, zm, imm == 270));
        }
        SveOpCode::Fcmla => {
            let rot = ((imm / 90) & 3) as u8;
            out.push(sve::fcmla(r.size, r.zd, r.pg, r.zn, r.zm, rot));
        }
        SveOpCode::Fmmla => out.push(if r.size == SveSize::D {
            sve::fmmla_d(r.zd, r.zn, r.zm)
        } else {
            sve::fmmla_s(r.zd, r.zn, r.zm)
        }),
        SveOpCode::Bfdot => out.push(sve::bfdot(r.zd, r.zn, r.zm)),
        SveOpCode::Bfmmla => out.push(sve::bfmmla(r.zd, r.zn, r.zm)),
        SveOpCode::Bfmlalb => out.push(sve::bfmlalb(r.zd, r.zn, r.zm)),
        SveOpCode::Bfmlalt => out.push(sve::bfmlalt(r.zd, r.zn, r.zm)),

        // --- Permutes, Unpack, Generic Scalable Vector & Tuples ---
        SveOpCode::Sel => out.push(sve::sel(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Ext => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::ext(r.zd, zm, (imm & 0xff) as u8));
        }
        SveOpCode::Tbl => out.push(sve::tbl(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Tbl2 => out.push(sve::tbl2(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Tbx => out.push(sve::tbx(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Trn1 | SveOpCode::Trn1q => out.push(sve::trn1(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Trn2 | SveOpCode::Trn2q => out.push(sve::trn2(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Uzp1 | SveOpCode::Uzp1q => out.push(sve::uzp1(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Uzp2 | SveOpCode::Uzp2q => out.push(sve::uzp2(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Zip1 | SveOpCode::Zip1q => out.push(sve::zip1(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Zip2 | SveOpCode::Zip2q => out.push(sve::zip2(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Rev | SveOpCode::VectorReverse => out.push(sve::rev(r.size, r.zd, r.zn)),
        SveOpCode::Revb => out.push(sve::revb(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Revh => out.push(sve::revh(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Revw => out.push(sve::revw(r.zd, r.pg, r.zn)),
        SveOpCode::Compact => out.push(sve::compact(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Splice => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::splice(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Clasta => {
            if scalar {
                out.push(sve::clasta_r(r.size, r.xd, r.pg, r.zm));
            } else {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::clasta_v(r.size, r.zd, r.pg, zm));
            }
        }
        SveOpCode::Clastb => {
            if scalar {
                out.push(sve::clastb_r(r.size, r.xd, r.pg, r.zm));
            } else {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::clastb_v(r.size, r.zd, r.pg, zm));
            }
        }
        SveOpCode::Lasta => {
            if scalar {
                out.push(sve::lasta_r(r.size, r.xd, r.pg, r.zn));
            } else {
                out.push(sve::lasta_v(r.size, r.zd, r.pg, r.zn));
            }
        }
        SveOpCode::Lastb => {
            if scalar {
                out.push(sve::lastb_r(r.size, r.xd, r.pg, r.zn));
            } else {
                out.push(sve::lastb_v(r.size, r.zd, r.pg, r.zn));
            }
        }
        SveOpCode::Insr => {
            if scalar {
                prep_destructive_z(out, r.zd, r.zn);
                out.push(sve::insr_r(r.size, r.zd, r.xn));
            } else {
                let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
                out.push(sve::insr_v(r.size, r.zd, zm));
            }
        }
        SveOpCode::Sunpklo => out.push(sve::sunpklo(r.size, r.zd, r.zn)),
        SveOpCode::Sunpkhi => out.push(sve::sunpkhi(r.size, r.zd, r.zn)),
        SveOpCode::Uunpklo => out.push(sve::uunpklo(r.size, r.zd, r.zn)),
        SveOpCode::Uunpkhi => out.push(sve::uunpkhi(r.size, r.zd, r.zn)),
        SveOpCode::VectorInsert => ext::emit_sve_vector_insert(imm, out, r),
        SveOpCode::TupleCreate2
        | SveOpCode::TupleCreate3
        | SveOpCode::TupleCreate4
        | SveOpCode::TupleGet
        | SveOpCode::TupleSet => {
            // Tuple register moves are handled directly at ISel/SSA level.
            emit_sve_move_z(out, r.zd, r.zn);
        }

        // --- SVE2 ---
        SveOpCode::Addhn => out.push(match (rnd, top) {
            (false, false) => sve::addhnb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::addhnt(r.size, r.zd, r.zn, r.zm),
            (true, false) => sve::raddhnb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::raddhnt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Subhn => out.push(match (rnd, top) {
            (false, false) => sve::subhnb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::subhnt(r.size, r.zd, r.zn, r.zm),
            (true, false) => sve::rsubhnb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::rsubhnt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Adcl => out.push(if top {
            sve::adclt(r.size == SveSize::D, r.zd, r.zn, r.zm)
        } else {
            sve::adclb(r.size == SveSize::D, r.zd, r.zn, r.zm)
        }),
        SveOpCode::Sbcl => out.push(if top {
            sve::sbclt(r.size == SveSize::D, r.zd, r.zn, r.zm)
        } else {
            sve::sbclb(r.size == SveSize::D, r.zd, r.zn, r.zm)
        }),
        SveOpCode::Addp => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::addp(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Minp => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(if signed {
                sve::sminp(r.size, r.zd, r.pg, zm)
            } else {
                sve::uminp(r.size, r.zd, r.pg, zm)
            });
        }
        SveOpCode::Maxp => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(if signed {
                sve::smaxp(r.size, r.zd, r.pg, zm)
            } else {
                sve::umaxp(r.size, r.zd, r.pg, zm)
            });
        }
        SveOpCode::Faddp => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::faddp(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fminp => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fminp(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fmaxp => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fmaxp(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fminnmp => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fminnmp(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Fmaxnmp => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::fmaxnmp(r.size, r.zd, r.pg, zm));
        }
        SveOpCode::Aba => out.push(if signed {
            sve::saba(r.size, r.zd, r.zn, r.zm)
        } else {
            sve::uaba(r.size, r.zd, r.zn, r.zm)
        }),
        SveOpCode::Abal => out.push(match (signed, top) {
            (true, false) => sve::sabalb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::sabalt(r.size, r.zd, r.zn, r.zm),
            (false, false) => sve::uabalb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::uabalt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Abdl => out.push(match (signed, top) {
            (true, false) => sve::sabdlb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::sabdlt(r.size, r.zd, r.zn, r.zm),
            (false, false) => sve::uabdlb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::uabdlt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Adalp => out.push(if signed {
            sve::sadalp(r.size, r.zd, r.pg, r.zn)
        } else {
            sve::uadalp(r.size, r.zd, r.pg, r.zn)
        }),
        SveOpCode::Addl => out.push(match (signed, top) {
            (true, false) => sve::saddlb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::saddlt(r.size, r.zd, r.zn, r.zm),
            (false, false) => sve::uaddlb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::uaddlt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Saddlbt => out.push(sve::saddlbt(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Addw => out.push(match (signed, top) {
            (true, false) => sve::saddwb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::saddwt(r.size, r.zd, r.zn, r.zm),
            (false, false) => sve::uaddwb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::uaddwt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Subl => out.push(match (signed, top) {
            (true, false) => sve::ssublb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::ssublt(r.size, r.zd, r.zn, r.zm),
            (false, false) => sve::usublb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::usublt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Ssublbt => out.push(sve::ssublbt(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Ssubltb => out.push(sve::ssubltb(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Subw => out.push(match (signed, top) {
            (true, false) => sve::ssubwb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::ssubwt(r.size, r.zd, r.zn, r.zm),
            (false, false) => sve::usubwb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::usubwt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Hadd => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(match (signed, rnd) {
                (true, false) => sve::shadd(r.size, r.zd, r.pg, zm),
                (false, false) => sve::uhadd(r.size, r.zd, r.pg, zm),
                (true, true) => sve::srhadd(r.size, r.zd, r.pg, zm),
                (false, true) => sve::urhadd(r.size, r.zd, r.pg, zm),
            });
        }
        SveOpCode::Hsub => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(match (signed, rev) {
                (true, false) => sve::shsub(r.size, r.zd, r.pg, zm),
                (false, false) => sve::uhsub(r.size, r.zd, r.pg, zm),
                (true, true) => sve::shsubr(r.size, r.zd, r.pg, zm),
                (false, true) => sve::uhsubr(r.size, r.zd, r.pg, zm),
            });
        }
        SveOpCode::Mlal => out.push(match (signed, top) {
            (true, false) => sve::smlalb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::smlalt(r.size, r.zd, r.zn, r.zm),
            (false, false) => sve::umlalb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::umlalt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Mlsl => out.push(match (signed, top) {
            (true, false) => sve::smlslb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::smlslt(r.size, r.zd, r.zn, r.zm),
            (false, false) => sve::umlslb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::umlslt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Mull => out.push(match (signed, top) {
            (true, false) => sve::smullb(r.size, r.zd, r.zn, r.zm),
            (true, true) => sve::smullt(r.size, r.zd, r.zn, r.zm),
            (false, false) => sve::umullb(r.size, r.zd, r.zn, r.zm),
            (false, true) => sve::umullt(r.size, r.zd, r.zn, r.zm),
        }),
        SveOpCode::Sqdmlal => out.push(if top {
            sve::sqdmlalt(r.size, r.zd, r.zn, r.zm)
        } else {
            sve::sqdmlalb(r.size, r.zd, r.zn, r.zm)
        }),
        SveOpCode::Sqdmlalbt => out.push(sve::sqdmlalbt(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Sqdmlsl => out.push(if top {
            sve::sqdmlslt(r.size, r.zd, r.zn, r.zm)
        } else {
            sve::sqdmlslb(r.size, r.zd, r.zn, r.zm)
        }),
        SveOpCode::Sqdmlslbt => out.push(sve::sqdmlslbt(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Sqdmulh => out.push(sve::sqdmulh(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Sqrdmulh => out.push(sve::sqrdmulh(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Sqrdmlah => out.push(sve::sqrdmlah(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Sqrdmlsh => out.push(sve::sqrdmlsh(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Sqdmull => out.push(if top {
            sve::sqdmullt(r.size, r.zd, r.zn, r.zm)
        } else {
            sve::sqdmullb(r.size, r.zd, r.zn, r.zm)
        }),
        SveOpCode::Sqabs => out.push(sve::sqabs(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Sqneg => out.push(sve::sqneg(r.size, r.zd, r.pg, r.zn)),
        SveOpCode::Qshl => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(match (signed, rnd) {
                (true, false) => sve::sqshl(r.size, r.zd, r.pg, zm),
                (false, false) => sve::uqshl(r.size, r.zd, r.pg, zm),
                (true, true) => sve::sqrshl(r.size, r.zd, r.pg, zm),
                (false, true) => sve::uqrshl(r.size, r.zd, r.pg, zm),
            });
        }
        SveOpCode::Sqshlu => {
            prep_destructive_z(out, r.zd, r.zn);
            out.push(sve::sqshlu_imm_m(
                r.size,
                r.zd,
                r.pg,
                (imm as u8).min(r.size.bits() as u8 - 1),
            ));
        }
        SveOpCode::Rshl => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(if signed {
                sve::srshl(r.size, r.zd, r.pg, zm)
            } else {
                sve::urshl(r.size, r.zd, r.pg, zm)
            });
        }
        SveOpCode::Rshr => {
            prep_destructive_z(out, r.zd, r.zn);
            let sh = (imm as u8).clamp(1, r.size.bits() as u8);
            out.push(if signed {
                sve::srshr_imm_m(r.size, r.zd, r.pg, sh)
            } else {
                sve::urshr_imm_m(r.size, r.zd, r.pg, sh)
            });
        }
        SveOpCode::Sra => {
            let sh = (imm as u8).clamp(1, r.size.bits() as u8);
            out.push(match (signed, rnd) {
                (true, false) => sve::ssra(r.size, r.zd, r.zn, sh),
                (false, false) => sve::usra(r.size, r.zd, r.zn, sh),
                (true, true) => sve::srsra(r.size, r.zd, r.zn, sh),
                (false, true) => sve::ursra(r.size, r.zd, r.zn, sh),
            });
        }
        SveOpCode::Shll => {
            let sh = (imm as u8).min((r.size.bits() / 2) as u8 - 1);
            out.push(match (signed, top) {
                (true, false) => sve::sshllb(r.size, r.zd, r.zn, sh),
                (true, true) => sve::sshllt(r.size, r.zd, r.zn, sh),
                (false, false) => sve::ushllb(r.size, r.zd, r.zn, sh),
                (false, true) => sve::ushllt(r.size, r.zd, r.zn, sh),
            });
        }
        SveOpCode::Sli => {
            let sh = (imm as u8).min(r.size.bits() as u8 - 1);
            out.push(sve::sli(r.size, r.zd, r.zn, sh));
        }
        SveOpCode::Sri => {
            let sh = (imm as u8).clamp(1, r.size.bits() as u8);
            out.push(sve::sri(r.size, r.zd, r.zn, sh));
        }
        SveOpCode::Shrn => {
            let sh = (imm as u8).clamp(1, (r.size.bits() / 2) as u8);
            out.push(match (rnd, top) {
                (false, false) => sve::shrnb(r.size, r.zd, r.zn, sh),
                (false, true) => sve::shrnt(r.size, r.zd, r.zn, sh),
                (true, false) => sve::rshrnb(r.size, r.zd, r.zn, sh),
                (true, true) => sve::rshrnt(r.size, r.zd, r.zn, sh),
            });
        }
        SveOpCode::Qshrn => {
            let sh = (imm as u8).clamp(1, (r.size.bits() / 2) as u8);
            let _ = sat;
            out.push(match (signed, rnd, top) {
                (true, false, false) => sve::sqshrnb(r.size, r.zd, r.zn, sh),
                (true, false, true) => sve::sqshrnt(r.size, r.zd, r.zn, sh),
                (true, true, false) => sve::sqrshrnb(r.size, r.zd, r.zn, sh),
                (true, true, true) => sve::sqrshrnt(r.size, r.zd, r.zn, sh),
                (false, false, false) => sve::uqshrnb(r.size, r.zd, r.zn, sh),
                (false, false, true) => sve::uqshrnt(r.size, r.zd, r.zn, sh),
                (false, true, false) => sve::uqrshrnb(r.size, r.zd, r.zn, sh),
                (false, true, true) => sve::uqrshrnt(r.size, r.zd, r.zn, sh),
            });
        }
        SveOpCode::Sqshrun => {
            let sh = (imm as u8).clamp(1, (r.size.bits() / 2) as u8);
            out.push(match (rnd, top) {
                (false, false) => sve::sqshrunb(r.size, r.zd, r.zn, sh),
                (false, true) => sve::sqshrunt(r.size, r.zd, r.zn, sh),
                (true, false) => sve::sqrshrunb(r.size, r.zd, r.zn, sh),
                (true, true) => sve::sqrshrunt(r.size, r.zd, r.zn, sh),
            });
        }
        SveOpCode::Qxtn => out.push(match (signed, top) {
            (true, false) => sve::sqxtnb(r.size, r.zd, r.zn),
            (true, true) => sve::sqxtnt(r.size, r.zd, r.zn),
            (false, false) => sve::uqxtnb(r.size, r.zd, r.zn),
            (false, true) => sve::uqxtnt(r.size, r.zd, r.zn),
        }),
        SveOpCode::Sqxtun => out.push(if top {
            sve::sqxtunt(r.size, r.zd, r.zn)
        } else {
            sve::sqxtunb(r.size, r.zd, r.zn)
        }),
        SveOpCode::Urecpe => out.push(sve::urecpe(r.zd, r.pg, r.zn)),
        SveOpCode::Ursqrte => out.push(sve::ursqrte(r.zd, r.pg, r.zn)),
        SveOpCode::Bsl => {
            let (zm, zk) = ext::prep_destructive_z3(out, r.zd, r.zn, r.zm, r.zk);
            out.push(sve::bsl(r.zd, zm, zk));
        }
        SveOpCode::Bsl1n => {
            let (zm, zk) = ext::prep_destructive_z3(out, r.zd, r.zn, r.zm, r.zk);
            out.push(sve::bsl1n(r.zd, zm, zk));
        }
        SveOpCode::Bsl2n => {
            let (zm, zk) = ext::prep_destructive_z3(out, r.zd, r.zn, r.zm, r.zk);
            out.push(sve::bsl2n(r.zd, zm, zk));
        }
        SveOpCode::Nbsl => {
            let (zm, zk) = ext::prep_destructive_z3(out, r.zd, r.zn, r.zm, r.zk);
            out.push(sve::nbsl(r.zd, zm, zk));
        }
        SveOpCode::Eor3 => {
            let (zm, zk) = ext::prep_destructive_z3(out, r.zd, r.zn, r.zm, r.zk);
            out.push(sve::eor3(r.zd, zm, zk));
        }
        SveOpCode::Bcax => {
            let (zm, zk) = ext::prep_destructive_z3(out, r.zd, r.zn, r.zm, r.zk);
            out.push(sve::bcax(r.zd, zm, zk));
        }
        SveOpCode::Xar => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            let rot = (imm as u8).clamp(1, r.size.bits() as u8);
            out.push(sve::xar(r.size, r.zd, zm, rot));
        }
        SveOpCode::Eorbt => out.push(sve::eorbt(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Eortb => out.push(sve::eortb(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Bdep => out.push(sve::bdep(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Bext => out.push(sve::bext(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Bgrp => out.push(sve::bgrp(r.size, r.zd, r.zn, r.zm)),
        SveOpCode::Cadd => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::cadd(r.size, r.zd, zm, imm == 270));
        }
        SveOpCode::Sqcadd => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::sqcadd(r.size, r.zd, zm, imm == 270));
        }
        SveOpCode::Cdot => out.push(sve::cdot(r.size, r.zd, r.zn, r.zm, ((imm / 90) & 3) as u8)),
        SveOpCode::Cmla => out.push(sve::cmla(r.size, r.zd, r.zn, r.zm, ((imm / 90) & 3) as u8)),
        SveOpCode::Sqrdcmlah => {
            out.push(sve::sqrdcmlah(r.size, r.zd, r.zn, r.zm, ((imm / 90) & 3) as u8));
        }
        SveOpCode::Histcnt => out.push(sve::histcnt(r.size, r.zd, r.pg, r.zn, r.zm)),
        SveOpCode::Histseg => out.push(sve::histseg(r.zd, r.zn, r.zm)),
        SveOpCode::Match => out.push(sve::match_sve2(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Nmatch => out.push(sve::nmatch_sve2(r.size, r.pd, r.pg, r.zn, r.zm)),
        SveOpCode::Pmul => out.push(sve::pmul(r.zd, r.zn, r.zm)),
        SveOpCode::PmullPair => out.push(if top {
            sve::pmullt(r.size, r.zd, r.zn, r.zm)
        } else {
            sve::pmullb(r.size, r.zd, r.zn, r.zm)
        }),
        SveOpCode::Aesd => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::aesd(r.zd, zm));
        }
        SveOpCode::Aese => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::aese(r.zd, zm));
        }
        SveOpCode::Aesimc => {
            prep_destructive_z(out, r.zd, r.zn);
            out.push(sve::aesimc(r.zd));
        }
        SveOpCode::Aesmc => {
            prep_destructive_z(out, r.zd, r.zn);
            out.push(sve::aesmc(r.zd));
        }
        SveOpCode::Sm4e => {
            let zm = prep_destructive_z2(out, r.zd, r.zn, r.zm);
            out.push(sve::sm4e(r.zd, zm));
        }
        SveOpCode::Sm4ekey => out.push(sve::sm4ekey(r.zd, r.zn, r.zm)),
        SveOpCode::Rax1 => out.push(sve::rax1(r.zd, r.zn, r.zm)),
    }
    let _ = (Shift::Lsl, PReg(0));
    Ok(())
}

/// Emits `rd = base + off` into `out` (using `x17` when `off` exceeds 12-bit imm range).
fn emit_add_off_words(out: &mut Vec<u32>, rd: Gpr, base: Gpr, off: i64) {
    let m = off.unsigned_abs();
    let op = if off < 0 { AddSubOp::Sub } else { AddSubOp::Add };
    if m == 0 {
        if rd != base {
            out.push(encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, rd, base, 0)));
        }
    } else if m < 4096 {
        out.push(encode(&A64Inst::add_imm(op, Size::X, rd, base, m as u16)));
    } else if m & 0xfff == 0 && (m >> 12) < 4096 {
        out.push(encode(&A64Inst::AddSubImm {
            op,
            size: Size::X,
            rd,
            rn: base,
            imm12: (m >> 12) as u16,
            lsl12: true,
        }));
    } else {
        for inst in materialize_imm64(Gpr::IP1, off as u64, Size::X).iter() {
            out.push(encode(inst));
        }
        out.push(encode(&A64Inst::AddSubExtended {
            op: AddSubOp::Add,
            size: Size::X,
            rd,
            rn: base,
            rm: Gpr::IP1,
            extend: Extend::Uxtx,
            amount: 0,
        }));
    }
}

/// Emits `addvl rd, rd, #vl_delta` in chunks of `-32..=31`.
fn emit_addvl_reg(out: &mut Vec<u32>, rd: Gpr, mut vl_delta: i32) {
    while vl_delta != 0 {
        let step = vl_delta.clamp(-32, 31) as i8;
        out.push(sve::addvl(rd, rd, step));
        vl_delta -= i32::from(step);
    }
}

/// Computes the base GPR pointing at the bottom of the scalable SVE frame region (`sp_after_sve`).
fn emit_sve_region_base(layout: &FrameLayout, out: &mut Vec<u32>) -> Gpr {
    if layout.realign > 0 {
        emit_add_off_words(out, Gpr::IP1, Gpr::FP, -i64::from(layout.csr_size));
        emit_addvl_reg(out, Gpr::IP1, -(layout.sve.total_vl_units as i32));
        Gpr::IP1
    } else if layout.locals_size > 0 {
        emit_add_off_words(out, Gpr::IP1, Gpr::SP, layout.locals_size as i64);
        Gpr::IP1
    } else {
        Gpr::SP
    }
}

/// Emits the scalable SVE prologue (`addvl sp, sp, #-N` + SVE CSR saves) when `!layout.sve.is_empty()`.
pub fn emit_sve_prologue_words(layout: &FrameLayout, out: &mut Vec<u32>) {
    if !layout.sve.is_empty() {
        layout.sve.emit_prologue(out);
    }
}

/// Emits the scalable SVE epilogue (restoring `sp` to the scalable region, reloading SVE CSRs,
/// and releasing `total_vl_units * VL`) when `!layout.sve.is_empty()`.
pub fn emit_sve_epilogue_words(layout: &FrameLayout, out: &mut Vec<u32>) {
    if layout.sve.is_empty() {
        return;
    }
    if layout.realign > 0 {
        emit_add_off_words(out, Gpr::SP, Gpr::FP, -i64::from(layout.csr_size));
        emit_addvl_sp(out, -(layout.sve.total_vl_units as i32));
    } else if layout.locals_size > 0 {
        emit_add_off_words(out, Gpr::SP, Gpr::SP, layout.locals_size as i64);
    }
    layout.sve.emit_epilogue(out);
}

/// Emits a scalable `Edit::{Move, Spill, Reload}` into `out`, returning `true` if handled.
pub fn emit_sve_edit(
    layout: &FrameLayout,
    alloc: &AllocOutput,
    edit: Edit,
    out: &mut Vec<u32>,
) -> bool {
    match edit {
        Edit::Move {
            from,
            to,
            class: RegClass::ScalableVec,
        } => {
            emit_sve_move_z(out, zreg(to), zreg(from));
            true
        }
        Edit::Move {
            from,
            to,
            class: RegClass::Predicate,
        } => {
            emit_sve_move_p(out, preg(to), preg(from));
            true
        }
        Edit::Spill {
            src,
            slot,
            class: RegClass::ScalableVec,
        } => {
            let base = emit_sve_region_base(layout, out);
            let d = &alloc.spill_slots.slots[slot.index()];
            let vl_off = layout.sve.z_spill_vl_offset(d.offset as u32);
            emit_sve_str_z_offset(out, zreg(src), base, vl_off);
            true
        }
        Edit::Spill {
            src,
            slot,
            class: RegClass::Predicate,
        } => {
            let base = emit_sve_region_base(layout, out);
            let d = &alloc.spill_slots.slots[slot.index()];
            let pl_off = layout.sve.p_spill_pl_offset(d.offset as u32);
            emit_sve_str_p_offset(out, preg(src), base, pl_off);
            true
        }
        Edit::Reload {
            slot,
            dst,
            class: RegClass::ScalableVec,
        } => {
            let base = emit_sve_region_base(layout, out);
            let d = &alloc.spill_slots.slots[slot.index()];
            let vl_off = layout.sve.z_spill_vl_offset(d.offset as u32);
            emit_sve_ldr_z_offset(out, zreg(dst), base, vl_off);
            true
        }
        Edit::Reload {
            slot,
            dst,
            class: RegClass::Predicate,
        } => {
            let base = emit_sve_region_base(layout, out);
            let d = &alloc.spill_slots.slots[slot.index()];
            let pl_off = layout.sve.p_spill_pl_offset(d.offset as u32);
            emit_sve_ldr_p_offset(out, preg(dst), base, pl_off);
            true
        }
        _ => false,
    }
}

/// Emits address computation for a scalable IR `StackSlot` (`rd = sve_base + vl_off * VL + addend`).
pub fn emit_sve_frame_addr(
    layout: &FrameLayout,
    rd: Gpr,
    obj: u32,
    addend: i64,
    out: &mut Vec<u32>,
) -> bool {
    if !layout.obj_is_scalable.get(obj as usize).copied().unwrap_or(false) {
        return false;
    }
    let base = emit_sve_region_base(layout, out);
    emit_add_off_words(out, rd, base, 0);
    let vl_off = layout.obj_offsets[obj as usize] as i32;
    emit_addvl_reg(out, rd, vl_off);
    if addend != 0 {
        emit_add_off_words(out, rd, rd, addend);
    }
    true
}

/// Resolves operands of a `SveVInst` and emits its A64 SVE/SVE2 machine words.
pub fn emit_sve_inst(
    os: Os,
    inst: &SveVInst,
    pregs: &[PReg],
    out: &mut Vec<u32>,
) -> Result<(), CodegenError> {
    let r = resolve_sve_emit_regs(inst, pregs);
    emit_sve_op(os, out, &inst.data, &r)
}
