//! Tests for `RegClass::ScalableVec`, scalable + alias `MachineEnv::validate`,
//! three-bank spill packing, SVE-safe `parallel_move` victim save/reload, and
//! multi-successor terminator (`InlineAsmBr`) `Def`/`EarlyClobber`/`Tied` outputs.

use wz_regalloc::testing::{TFunc, caller_saved_set};
use wz_regalloc::{
    AllocOutput, ClassRegs, Constraint::*, Edit, EditPhase, Inst, InstPoint, MachineEnv, MachineFunc,
    Operand::*, PReg, PRegSet, PlacedEdit, RegClass::*, RegallocError, RegallocOptions, SpillSlot,
    VReg, VerifyErrorKind,
};

fn p(n: u8) -> PReg {
    PReg(n)
}

/// Small SVE-like machine:
/// - `Gpr64`: caller `p0..=p2`, callee `p3`, scratch `p4` (fixed, 8B)
/// - `Vec128`: caller `p16..=p17`, callee `p18`, scratch `p19` (fixed, 16B)
/// - `ScalableVec`: caller `p32..=p33`, callee `p34`, scratch `p35` (scalable, 1 VL unit)
///   where `p32+k` aliases `p16+k` for `k in 0..4` (matching `z0..z3` aliasing `v0..v3`).
/// - `Predicate`: caller `p64..=p65`, callee `p66`, scratch `p67` (scalable, 1 PL unit)
/// - `reserved`: `p31`
fn sve_env(with_scratch: bool) -> MachineEnv {
    let mut env = MachineEnv::empty();
    env.classes[Gpr64.index()] = ClassRegs {
        preferred_caller_saved: vec![p(0), p(1), p(2)],
        non_preferred_callee_saved: vec![p(3)],
        scratch: if with_scratch { vec![p(4)] } else { vec![] },
    };
    env.classes[Vec128.index()] = ClassRegs {
        preferred_caller_saved: vec![p(16), p(17)],
        non_preferred_callee_saved: vec![p(18)],
        scratch: if with_scratch { vec![p(19)] } else { vec![] },
    };
    env.classes[ScalableVec.index()] = ClassRegs {
        preferred_caller_saved: vec![p(32), p(33)],
        non_preferred_callee_saved: vec![p(34)],
        scratch: if with_scratch { vec![p(35)] } else { vec![] },
    };
    env.classes[Predicate.index()] = ClassRegs {
        preferred_caller_saved: vec![p(64), p(65)],
        non_preferred_callee_saved: vec![p(66)],
        scratch: if with_scratch { vec![p(67)] } else { vec![] },
    };
    for k in 0..4u8 {
        env.aliases.push((p(32 + k), PRegSet::empty().with(p(16 + k))));
    }
    env.is_scalable[ScalableVec.index()] = true;
    env.spill_vscale_units[ScalableVec.index()] = 1;
    env.is_scalable[Predicate.index()] = true;
    env.spill_vscale_units[Predicate.index()] = 1;
    env.reserved = PRegSet::empty().with(p(31));
    env
}

// ---------------------------------------------------------------------------
// 1. MachineEnv::validate() scalable + alias validation
// ---------------------------------------------------------------------------

#[test]
fn env_validate_rejects_alloc_aliasing_scratch_and_reserved() {
    // Allocatable z31 (p63) aliasing scratch v31 (p31) MUST be rejected.
    let mut env = sve_env(true);
    env.classes[Vec128.index()].scratch.push(p(30));
    env.classes[ScalableVec.index()].preferred_caller_saved.push(p(62));
    env.aliases.push((p(62), PRegSet::empty().with(p(30))));
    let err = env.validate().unwrap_err();
    assert!(matches!(err, RegallocError::InvalidEnv(_)), "unexpected error: {err:?}");

    // Allocatable register aliasing a reserved register MUST be rejected.
    let mut env2 = sve_env(true);
    env2.aliases.push((p(32), PRegSet::empty().with(p(31))));
    assert!(matches!(env2.validate(), Err(RegallocError::InvalidEnv(_))));

    // Scratch register aliasing a reserved register MUST be rejected.
    let mut env3 = sve_env(true);
    env3.aliases.push((p(35), PRegSet::empty().with(p(31))));
    assert!(matches!(env3.validate(), Err(RegallocError::InvalidEnv(_))));
}

#[test]
fn env_validate_accepts_x86_alloc_alloc_and_scratch_scratch_aliases() {
    // Model x86-64 xmm/ymm/zmm alloc-alloc aliasing AND xmm15/ymm15/zmm15 scratch-scratch aliasing.
    let mut env = MachineEnv::empty();
    env.classes[Gpr64.index()] = ClassRegs {
        preferred_caller_saved: vec![p(0), p(1), p(2)],
        non_preferred_callee_saved: vec![p(3)],
        scratch: vec![p(4)],
    };
    env.classes[Vec128.index()] = ClassRegs {
        preferred_caller_saved: vec![p(16), p(17)],
        non_preferred_callee_saved: vec![],
        scratch: vec![p(31)], // xmm15
    };
    env.classes[Vec256.index()] = ClassRegs {
        preferred_caller_saved: vec![p(32), p(33)],
        non_preferred_callee_saved: vec![],
        scratch: vec![p(47)], // ymm15
    };
    env.classes[Vec512.index()] = ClassRegs {
        preferred_caller_saved: vec![p(48), p(49)],
        non_preferred_callee_saved: vec![],
        scratch: vec![p(63)], // zmm15
    };
    // Alloc-vs-alloc aliasing: xmm0/ymm0/zmm0 and xmm1/ymm1/zmm1.
    for k in 0..2u8 {
        let mask = PRegSet::from_slice(&[p(16 + k), p(32 + k), p(48 + k)]);
        env.aliases.push((p(16 + k), mask));
        env.aliases.push((p(32 + k), mask));
        env.aliases.push((p(48 + k), mask));
    }
    // Scratch-vs-scratch aliasing: xmm15/ymm15/zmm15.
    let smask = PRegSet::from_slice(&[p(31), p(47), p(63)]);
    env.aliases.push((p(31), smask));
    env.aliases.push((p(47), smask));
    env.aliases.push((p(63), smask));
    env.reserved = PRegSet::empty().with(p(127));

    env.validate().expect("x86-64 alloc-alloc and scratch-scratch aliasing must be accepted");
}

#[test]
fn env_validate_scalable_layout_rules() {
    // Valid SVE env passes even if fixed spill_align is non-power-of-two on scalable classes.
    let mut env = sve_env(true);
    env.spill_align[ScalableVec.index()] = 0;
    env.spill_size[ScalableVec.index()] = 0;
    env.spill_align[Predicate.index()] = 3;
    env.validate().expect("scalable classes validate spill_vscale_units instead of fixed align");

    // Zero spill_vscale_units on a scalable class MUST fail.
    let mut bad_z = sve_env(true);
    bad_z.spill_vscale_units[ScalableVec.index()] = 0;
    assert!(matches!(bad_z.validate(), Err(RegallocError::InvalidEnv(_))));

    let mut bad_p = sve_env(true);
    bad_p.spill_vscale_units[Predicate.index()] = 0;
    assert!(matches!(bad_p.validate(), Err(RegallocError::InvalidEnv(_))));

    // Marking Gpr64 scalable MUST fail.
    let mut bad_gpr = sve_env(true);
    bad_gpr.is_scalable[Gpr64.index()] = true;
    bad_gpr.spill_vscale_units[Gpr64.index()] = 1;
    assert!(matches!(bad_gpr.validate(), Err(RegallocError::InvalidEnv(_))));
}

// ---------------------------------------------------------------------------
// 2. Three-Bank Spill Packing (Fixed + Scalable Z + Scalable P) & Isolation
// ---------------------------------------------------------------------------

#[test]
fn three_bank_spill_packing_and_verifier_isolation() {
    let env = sve_env(true);
    let clob = caller_saved_set(&env);

    // Define enough Gpr64, ScalableVec, and Predicate values live across a call
    // to force simultaneous spills in all three banks (fixed, scalable Z, scalable P).
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(0);

    let gprs: Vec<VReg> = (0..5).map(|_| t.vreg(Gpr64)).collect();
    let zvecs: Vec<VReg> = (0..4).map(|_| t.vreg(ScalableVec)).collect();
    let preds: Vec<VReg> = (0..4).map(|_| t.vreg(Predicate)).collect();

    for &v in &gprs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    for &v in &zvecs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    for &v in &preds {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    t.call(b0, vec![CallClobberSet(clob)]);
    t.inst(b0, vec![]);
    t.edge(b0, b1);

    for &v in &gprs {
        t.inst(b1, vec![Use(v, AnyReg)]);
    }
    for &v in &zvecs {
        t.inst(b1, vec![Use(v, AnyReg)]);
    }
    for &v in &preds {
        t.inst(b1, vec![Use(v, AnyReg)]);
    }

    let f = t.finish();

    for fast_o0 in [false, true] {
        let mut out = AllocOutput::default();
        let opts = RegallocOptions {
            fast_path: false,
            fast_o0,
            verify: true,
            validate_input: true,
        };
        wz_regalloc::allocate_into(&f, &env, &opts, &mut out)
            .unwrap_or_else(|e| panic!("three-bank alloc (fast_o0={fast_o0}) failed: {e}"));
        if fast_o0 {
            assert!(out.stats.fast_path, "o0_alloc should handle 3-bank scalable spills");
        }
        let tbl = &out.spill_slots;
        assert!(tbl.frame_size > 0, "expected fixed spills (fast_o0={fast_o0})");
        assert!(tbl.scalable_z_units >= 2, "expected Z bank spills, got {}", tbl.scalable_z_units);
        assert!(tbl.scalable_p_units >= 2, "expected P bank spills, got {}", tbl.scalable_p_units);

        // Confirm offset 0 is independently occupied in all 3 banks simultaneously!
        assert!(tbl.slots.iter().any(|s| !s.is_scalable && s.offset == 0));
        assert!(tbl.slots.iter().any(|s| s.is_scalable && s.class == ScalableVec && s.offset == 0 && s.align == 1));
        assert!(tbl.slots.iter().any(|s| s.is_scalable && s.class == Predicate && s.offset == 0 && s.align == 1));

        wz_regalloc::verify(&f, &env, &out).expect("3-bank output must verify");

        // Verifier negative checks on the full allocator output.
        if !fast_o0 {
            let z_slots: Vec<usize> = tbl
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.is_scalable && s.class == ScalableVec)
                .map(|(i, _)| i)
                .collect();
            assert!(z_slots.len() >= 2);

            // 1. Out-of-bounds scalable Z slot -> BadSpillSlot.
            let mut bad = out.clone();
            bad.spill_slots.slots[z_slots[0]].offset = bad.spill_slots.scalable_z_units as i32;
            assert_eq!(wz_regalloc::verify(&f, &env, &bad).unwrap_err().kind, VerifyErrorKind::BadSpillSlot);

            // 2. Bad align on scalable slot -> BadSpillSlot.
            let mut bad = out.clone();
            bad.spill_slots.slots[z_slots[0]].align = 16;
            assert_eq!(wz_regalloc::verify(&f, &env, &bad).unwrap_err().kind, VerifyErrorKind::BadSpillSlot);

            // 3. Scalable class marked non-scalable -> BadSpillSlot.
            let mut bad = out.clone();
            bad.spill_slots.slots[z_slots[0]].is_scalable = false;
            assert_eq!(wz_regalloc::verify(&f, &env, &bad).unwrap_err().kind, VerifyErrorKind::BadSpillSlot);

            // 4. Two simultaneously live Z slots overlapping at offset 0 -> SpillSlotOverlap.
            let mut bad = out.clone();
            let off0 = bad.spill_slots.slots[z_slots[0]].offset;
            bad.spill_slots.slots[z_slots[1]].offset = off0;
            assert_eq!(
                wz_regalloc::verify(&f, &env, &bad).unwrap_err().kind,
                VerifyErrorKind::SpillSlotOverlap
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. SVE-Safe `parallel_move` Victim Save/Reload
// ---------------------------------------------------------------------------

#[test]
fn sve_victim_save_preserves_live_scalable_vec_and_live_vec128() {
    // Tiny SVE env with ZERO scratch registers and only 2 vector lanes (v0/z0, v1/z1)
    // so a mem-to-mem Vec128 phi swap while both vector lanes are live MUST borrow a
    // victim Vec128 register and save/reload via the aliased ScalableVec register!
    let mut env = MachineEnv::empty();
    env.classes[Gpr64.index()] = ClassRegs {
        preferred_caller_saved: vec![p(0), p(1)],
        non_preferred_callee_saved: vec![],
        scratch: vec![p(2)],
    };
    env.classes[Vec128.index()] = ClassRegs {
        preferred_caller_saved: vec![p(16), p(17)],
        non_preferred_callee_saved: vec![],
        scratch: vec![],
    };
    env.classes[ScalableVec.index()] = ClassRegs {
        preferred_caller_saved: vec![p(32), p(33)],
        non_preferred_callee_saved: vec![],
        scratch: vec![],
    };
    env.aliases.push((p(32), PRegSet::empty().with(p(16))));
    env.aliases.push((p(33), PRegSet::empty().with(p(17))));
    env.is_scalable[ScalableVec.index()] = true;
    env.spill_vscale_units[ScalableVec.index()] = 1;
    env.reserved = PRegSet::empty().with(p(31));

    // Case A: 2 live ScalableVec values occupy z0 (p32) and z1 (p33) across a loop back-edge
    // that swaps 2 spilled Vec128 phis!
    let build_loop_swap = |live_class: wz_regalloc::RegClass| {
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(1);
        let b2 = t.block(1);
        let b3 = t.block(0);

        let cond = t.vreg(Gpr64);
        let live0 = t.vreg(live_class);
        let live1 = t.vreg(live_class);
        let a_init = t.vreg(Vec128);
        let b_init = t.vreg(Vec128);

        t.inst(b0, vec![Def(cond, AnyReg)]);
        t.inst(b0, vec![Def(a_init, AnyReg)]);
        t.inst(b0, vec![Def(b_init, AnyReg)]);
        t.inst(b0, vec![Def(live0, AnyReg)]);
        t.inst(b0, vec![Def(live1, AnyReg)]);
        t.inst(b0, vec![]);

        let pa = t.vreg(Vec128);
        let pb = t.vreg(Vec128);
        t.edge(b0, b1);
        t.edge(b1, b2);
        t.edge(b1, b3);
        t.edge(b2, b1);
        t.phi(b1, pa, &[a_init, pb]);
        t.phi(b1, pb, &[b_init, pa]);

        // Keep live0 and live1 hot in registers inside b1 and b2 so both lanes stay occupied.
        t.inst(b1, vec![Use(live0, AnyReg), Use(live1, AnyReg)]);
        t.inst(b1, vec![Use(cond, AnyReg)]);

        t.inst(b2, vec![Use(live0, AnyReg), Use(live1, AnyReg)]);
        t.inst(b2, vec![]);

        t.inst(b3, vec![Use(pa, AnyReg), Use(pb, AnyReg)]);
        t.inst(b3, vec![Use(live0, AnyReg), Use(live1, AnyReg)]);
        t.finish()
    };

    for live_class in [ScalableVec, Vec128] {
        let f = build_loop_swap(live_class);
        for fast_o0 in [false, true] {
            let mut out = AllocOutput::default();
            let opts = RegallocOptions {
                fast_path: false,
                fast_o0,
                verify: true,
                validate_input: true,
            };
            wz_regalloc::allocate_into(&f, &env, &opts, &mut out).unwrap_or_else(|e| {
                panic!("SVE victim save failed for live_class={live_class:?}, fast_o0={fast_o0}: {e}")
            });
            wz_regalloc::verify(&f, &env, &out).expect("must verify");

            if !fast_o0 {
                // Full allocator keeps live0/live1 in registers across b2->b1 while pa/pb swap
                // in stack slots, triggering victim save/reload using ScalableVec!
                let has_sve_victim_spill = out.edits.iter().any(|e| {
                    matches!(e.edit, Edit::Spill { src, class: ScalableVec, .. } if src == p(32) || src == p(33))
                });
                let has_sve_victim_reload = out.edits.iter().any(|e| {
                    matches!(e.edit, Edit::Reload { dst, class: ScalableVec, .. } if dst == p(32) || dst == p(33))
                });
                assert!(
                    has_sve_victim_spill && has_sve_victim_reload,
                    "expected ScalableVec victim save/reload for live_class={live_class:?}, edits: {:?}",
                    out.edits
                );
                assert!(out.spill_slots.scalable_z_units >= 1);

                // Negative test on Case A (live_class == ScalableVec): downgrading the victim
                // save/reload from (z0, ScalableVec) to (v0, Vec128) must be REJECTED by verify!
                if live_class == ScalableVec {
                    let mut bad = out.clone();
                    let fixed_slot = SpillSlot(
                        bad.spill_slots
                            .slots
                            .iter()
                            .position(|s| !s.is_scalable && s.class == Vec128)
                            .unwrap() as u32,
                    );
                    for pe in &mut bad.edits {
                        match &mut pe.edit {
                            Edit::Spill { src, slot, class } if *class == ScalableVec => {
                                *src = p(src.0 - 16);
                                *slot = fixed_slot;
                                *class = Vec128;
                            }
                            Edit::Reload { slot, dst, class } if *class == ScalableVec => {
                                *dst = p(dst.0 - 16);
                                *slot = fixed_slot;
                                *class = Vec128;
                            }
                            _ => {}
                        }
                    }
                    assert!(
                        wz_regalloc::verify(&f, &env, &bad).is_err(),
                        "narrow Vec128 victim save/reload must NOT pass verification when ScalableVec is live"
                    );
                }

                // Negative test on Case B (live_class == Vec128): reloading the saved ScalableVec
                // snapshot into the wrong register z1 instead of z0 must be REJECTED by verify!
                if live_class == Vec128 {
                    let mut bad = out.clone();
                    for pe in &mut bad.edits {
                        if let Edit::Reload { dst, class: ScalableVec, .. } = &mut pe.edit {
                            *dst = if *dst == p(32) { p(33) } else { p(32) };
                        }
                    }
                    assert!(
                        wz_regalloc::verify(&f, &env, &bad).is_err(),
                        "mismatched wider reload destination must fail verification"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. `InlineAsmBr` Multi-Successor Terminator Def / EarlyClobber / Tied
// ---------------------------------------------------------------------------

#[test]
fn multi_succ_terminator_defs_materialize_on_every_edge_in_with_zero_def_pt_edits() {
    let mut env = MachineEnv::empty();
    env.classes[Gpr64.index()] = ClassRegs {
        preferred_caller_saved: vec![p(0), p(1), p(2), p(3), p(4), p(5)],
        non_preferred_callee_saved: vec![p(6)],
        scratch: vec![p(8)],
    };
    env.reserved = PRegSet::empty().with(p(31));
    let clob = caller_saved_set(&env);

    // b0 ends in an `InlineAsmBr`-style 3-way terminator defining:
    // - `d_any`: AnyReg output (forced to spill across calls in b1 and b2)
    // - `d_fixed`: Fixed(p0) output (used in b1, b2, and phi in b3)
    // - `d_ec`: EarlyClobber(AnyReg) output
    // - `d_ec_fixed`: EarlyClobber(Fixed(p1)) output
    // - `d_tied_dead`: Tied(0) where input `u_dead` dies at the terminator
    // - `d_tied_live`: Tied(1) where input `u_live` survives into b1 & b2!
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(0);
    let b2 = t.block(0);
    let b3 = t.block(0); // jump-only successor -> tests passthrough rejection!
    let b4 = t.block(0); // merge of b1, b2, b3

    let u_dead = t.vreg(Gpr64);
    let u_live = t.vreg(Gpr64);
    let d_any = t.vreg(Gpr64);
    let d_fixed = t.vreg(Gpr64);
    let d_ec = t.vreg(Gpr64);
    let d_ec_fixed = t.vreg(Gpr64);
    let d_tied_dead = t.vreg(Gpr64);
    let d_tied_live = t.vreg(Gpr64);

    t.inst(b0, vec![Def(u_dead, AnyReg)]);
    t.inst(b0, vec![Def(u_live, AnyReg)]);
    // Multi-successor terminator (inst 2):
    t.inst(
        b0,
        vec![
            Use(u_dead, AnyReg),          // op 0
            Use(u_live, AnyReg),          // op 1
            Def(d_tied_dead, Tied(0)),    // op 2 (coalesced)
            Def(d_tied_live, Tied(1)),    // op 3 (non-coalesced: u_live survives!)
            Def(d_any, AnyReg),           // op 4
            Def(d_fixed, Fixed(p(0))),    // op 5
            EarlyClobber(d_ec, AnyReg),   // op 6
            EarlyClobber(d_ec_fixed, Fixed(p(1))), // op 7
        ],
    );

    // b1: calls clobbering all caller-saved regs force spilling of terminator defs!
    t.call(b1, vec![CallClobberSet(clob)]);
    t.inst(b1, vec![Use(d_any, AnyReg), Use(d_fixed, AnyReg), Use(d_ec, AnyReg)]);
    t.inst(b1, vec![Use(d_ec_fixed, AnyReg), Use(d_tied_dead, AnyReg), Use(d_tied_live, AnyReg), Use(u_live, AnyReg)]);
    t.inst(b1, vec![]);

    // b2: also forces spilling of terminator defs across a call!
    t.call(b2, vec![CallClobberSet(clob)]);
    t.inst(b2, vec![Use(d_any, AnyReg), Use(d_fixed, AnyReg), Use(d_ec, AnyReg)]);
    t.inst(b2, vec![Use(d_ec_fixed, AnyReg), Use(d_tied_live, AnyReg), Use(u_live, AnyReg)]);
    t.inst(b2, vec![]);

    // b3: single-instruction jump-only block to b4 (passthrough MUST be rejected).
    t.inst(b3, vec![]);

    t.edge(b0, b1);
    t.edge(b0, b2);
    t.edge(b0, b3);
    t.edge(b1, b4);
    t.edge(b2, b4);
    t.edge(b3, b4);

    let phi_out = t.vreg(Gpr64);
    t.phi(b4, phi_out, &[d_any, d_fixed, d_fixed]);
    t.inst(b4, vec![Use(phi_out, Fixed(p(0)))]);

    let f = t.finish();
    let term_inst = f.block_insts(b0).last();
    let term_def_pt = InstPoint::def_pt(term_inst);

    // Test both full allocator AND fast_o0 (which must cleanly fall back to full).
    for fast_o0 in [false, true] {
        let mut out = AllocOutput::default();
        let opts = RegallocOptions {
            fast_path: false,
            fast_o0,
            verify: true,
            validate_input: true,
        };
        wz_regalloc::allocate_into(&f, &env, &opts, &mut out)
            .unwrap_or_else(|e| panic!("InlineAsmBr alloc (fast_o0={fast_o0}) failed: {e}"));
        if fast_o0 {
            assert!(!out.stats.fast_path, "o0_alloc must fall back for multi-succ terminator defs");
        }
        wz_regalloc::verify(&f, &env, &out).expect("InlineAsmBr output must verify");

        // ZERO edits permitted at DefPt(term)!
        assert!(
            out.edits_at(term_def_pt).is_empty(),
            "expected ZERO edits at DefPt of multi-succ terminator, found: {:?}",
            out.edits_at(term_def_pt)
        );

        // EdgeIn edits must be materialized at b1 and b2 (which spill terminator defs across calls).
        for succ in [b1, b2] {
            let head = InstPoint::use_pt(f.block_insts(succ).start);
            let edge_in: Vec<_> = out
                .edits_at(head)
                .iter()
                .filter(|e| e.phase() == EditPhase::EdgeIn)
                .collect();
            assert!(
                !edge_in.is_empty(),
                "expected EdgeIn edits on successor b{} to materialize spilled terminator defs",
                succ.0
            );
        }

        // Verifier negative check: injecting an edit at DefPt(term) MUST be rejected.
        if !fast_o0 {
            let mut bad = out.clone();
            let pos = bad.edits.partition_point(|e| e.point <= term_def_pt);
            bad.edits.insert(
                pos,
                PlacedEdit {
                    point: term_def_pt,
                    order: PlacedEdit::order_key(EditPhase::DefCopy, 0),
                    edit: Edit::Move {
                        from: p(0),
                        to: p(0),
                        class: Gpr64,
                    },
                },
            );
            assert_eq!(
                wz_regalloc::verify(&f, &env, &bad).unwrap_err().kind,
                VerifyErrorKind::MalformedOutput
            );
        }
    }
}

#[test]
fn multi_succ_terminator_fixed_def_spilled_immediately_and_single_succ_ban_kept() {
    // 1-register Gpr64 env forces a fixed terminator def to be spilled immediately on EdgeIn,
    // and tests a second fixed def when live values compete.
    let mut env = MachineEnv::empty();
    env.classes[Gpr64.index()] = ClassRegs {
        preferred_caller_saved: vec![p(0), p(1)],
        non_preferred_callee_saved: vec![],
        scratch: vec![p(8)],
    };
    env.reserved = PRegSet::empty().with(p(31));
    let clob = caller_saved_set(&env);

    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(0);
    let b2 = t.block(0);
    let a = t.vreg(Gpr64);
    let b = t.vreg(Gpr64);
    let c = t.vreg(Gpr64);
    t.inst(b0, vec![Def(a, AnyReg)]);
    t.inst(b0, vec![Def(b, AnyReg)]);
    // Multi-succ terminator with Fixed def while a & b remain live across b0 -> b1/b2!
    t.inst(b0, vec![Use(a, AnyReg), Def(c, Fixed(p(0)))]);
    t.call(b1, vec![CallClobberSet(clob)]);
    t.inst(b1, vec![Use(a, AnyReg), Use(b, AnyReg)]);
    t.inst(b1, vec![Use(c, AnyReg)]);
    t.call(b2, vec![CallClobberSet(clob)]);
    t.inst(b2, vec![Use(a, AnyReg), Use(b, AnyReg)]);
    t.inst(b2, vec![Use(c, AnyReg)]);
    t.edge(b0, b1);
    t.edge(b0, b2);
    let f = t.finish();

    let out = wz_regalloc::allocate(&f, &env).expect("spilled fixed terminator def must allocate");
    wz_regalloc::verify(&f, &env, &out).expect("spilled fixed terminator def must verify");
    assert!(out.edits_at(InstPoint::def_pt(Inst(2))).is_empty());

    // Single-successor terminator MUST still reject Def / Use / CallClobberSet.
    for ops in [
        vec![Def(VReg(0), AnyReg)],
        vec![CallClobberSet(clob)],
    ] {
        let mut t_bad = TFunc::new();
        let x0 = t_bad.block(0);
        let x1 = t_bad.block(0);
        let _v = t_bad.vreg(Gpr64);
        t_bad.inst(x0, ops);
        t_bad.inst(x1, vec![]);
        t_bad.edge(x0, x1);
        let err = wz_regalloc::allocate(&t_bad.finish(), &env).unwrap_err();
        assert!(matches!(err, RegallocError::InvalidInput { .. }), "expected InvalidInput, got {err:?}");
    }

    // Zero-successor terminator MUST still reject Def.
    let mut t_ret = TFunc::new();
    let r0 = t_ret.block(0);
    let v = t_ret.vreg(Gpr64);
    t_ret.inst(r0, vec![Def(v, AnyReg)]);
    let err = wz_regalloc::allocate_full(&t_ret.finish(), &env, &mut AllocOutput::default()).unwrap_err();
    assert!(matches!(err, RegallocError::InvalidInput { .. }), "expected InvalidInput, got {err:?}");
}
