use super::*;
use crate::fuzz::diff_check_pipeline;
use crate::passes::{CfgSimplifyPass, DseAdcePass, GvnPass, LoopRotatePass};
use crate::pipeline::OptPipeline;
use wz_ir::{
    CallingConv, FCmpPred, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, TargetSpec,
    verify_module,
};
use wz_target::OptLevel;

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const STRICT: InstFlags = InstFlags::NONE;

fn pipeline(target: TargetSpec) -> OptPipeline {
    let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_function_pass(FpLoops);
    pipe.add_function_pass(LoopRotatePass);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.add_function_pass(GvnPass);
    pipe.add_function_pass(DseAdcePass);
    pipe
}

fn contains(f: &Function, op: Opcode, ty: TypeId) -> bool {
    f.insts
        .iter()
        .zip(&f.inst_links)
        .any(|(i, l)| l.block.is_valid() && i.op == op && f.value_type(i.result) == Some(ty))
}

// A damped oscillation over consecutive samples. A lane can fall back
// below the threshold after failing it. Its first failure must stick.
#[test]
fn bounded_oscillation_keeps_first_exit_and_rejects_side_effects() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for store in [false, true] {
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("oscillation", vec![I, F], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let n = b.param(0);
        let gain = b.param(1);
        let slot = b.create_slot(8, 8);
        let [entry, outer, header, step, early, end, join, back, done] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let ptr = b.addr_of_slot(slot);
        let z = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let limit = b.const_int(I, 16);
        let zero = b.const_float_bits(F, 0);
        let bound = b.const_float_bits(F, 6.5f64.to_bits() as u128);
        b.jump(outer);
        b.switch_to_block(outer);
        let (xid, x) = b.phi(I, &[(entry, z)]);
        let (aid, acc) = b.phi(I, &[(entry, z)]);
        let next = b.add(x, one);
        let sample = b.cast(Opcode::UIToFP, x, F);
        let drive = b.binop(Opcode::FMul, STRICT, sample, gain);
        b.jump(header);
        b.switch_to_block(header);
        let (ki, k) = b.phi(I, &[(outer, z)]);
        let (ui, u) = b.phi(F, &[(outer, zero)]);
        let (vi, v) = b.phi(F, &[(outer, zero)]);
        let sum = b.binop(Opcode::FAdd, STRICT, u, v);
        let keep = b.fcmp(FCmpPred::Ole, sum, bound);
        b.branch(keep, step, early);
        b.switch_to_block(step);
        let u1 = b.binop(Opcode::FSub, STRICT, drive, v);
        let v1 = b.binop(Opcode::FMul, STRICT, u, gain);
        if store {
            b.store(ptr, v1, 8);
        }
        let k1 = b.add(k, one);
        b.add_phi_incoming(ki, step, k1);
        b.add_phi_incoming(ui, step, u1);
        b.add_phi_incoming(vi, step, v1);
        let more = b.icmp(ICmpPred::Ult, k1, limit);
        b.branch(more, header, end);
        b.switch_to_block(end);
        b.jump(join);
        b.switch_to_block(early);
        b.jump(join);
        b.switch_to_block(join);
        let (_, a) = b.phi(F, &[(early, u), (end, u1)]);
        let (_, c) = b.phi(F, &[(early, v), (end, v1)]);
        let sum = b.binop(Opcode::FAdd, STRICT, a, c);
        let pass = b.fcmp(FCmpPred::Ole, sum, bound);
        let bit = b.cast(Opcode::ZExt, pass, I);
        let shifted = b.binop(Opcode::Shl, STRICT, acc, one);
        let word = b.add(shifted, bit);
        b.jump(back);
        b.switch_to_block(back);
        b.add_phi_incoming(xid, back, next);
        b.add_phi_incoming(aid, back, word);
        let again = b.icmp(ICmpPred::Ult, next, n);
        b.branch(again, outer, done);
        b.switch_to_block(done);
        b.ret(&[word]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        for (n, g) in [
            (1, 1.0),
            (7, 1.0),
            (8, 0.25),
            (9, 0.5),
            (25, 0.2),
            (19, f64::NAN),
            (33, -0.0),
            (31, f64::INFINITY),
        ] {
            let after = diff_check_pipeline(
                &m,
                &pipeline(target),
                id,
                &[InterpValue::i64(n), InterpValue::f64(g)],
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(
                contains(
                    after.defined_func(id).unwrap(),
                    Opcode::FCmp,
                    TypeId::V128_I64
                ),
                !store
            );
        }
    }
}

#[test]
fn packs_independent_decays_without_reordering_their_sum() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let id = mb.declare_function("decays", vec![I, F], vec![F], CallingConv::Rust);
    let mut b = mb.build_function(id);
    let n = b.param(0);
    let scale = b.param(1);
    let [entry, body, exit] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let z = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let starts: Vec<_> = (1..=10)
        .map(|i| b.const_float_bits(F, (i as f64).to_bits() as u128))
        .collect();
    let run = b.icmp(ICmpPred::Ult, z, n);
    b.branch(run, body, exit);
    b.switch_to_block(body);
    let (ki, k) = b.phi(I, &[(entry, z)]);
    let states: Vec<_> = starts.iter().map(|&s| b.phi(F, &[(entry, s)])).collect();
    let mut updates = Vec::new();
    let mut sums = Vec::new();
    for pair in states.as_chunks::<2>().0 {
        let mut squares = Vec::new();
        for &(pi, x) in pair {
            let dx = b.binop(Opcode::FMul, STRICT, x, scale);
            let next = b.binop(Opcode::FSub, STRICT, x, dx);
            b.add_phi_incoming(pi, body, next);
            updates.push(next);
            squares.push(b.binop(Opcode::FMul, STRICT, next, next));
        }
        sums.push(b.binop(Opcode::FAdd, STRICT, squares[0], squares[1]));
    }
    let total = sums
        .into_iter()
        .reduce(|a, c| b.binop(Opcode::FAdd, STRICT, a, c))
        .unwrap();
    let k1 = b.add(k, one);
    b.add_phi_incoming(ki, body, k1);
    let more = b.icmp(ICmpPred::Ult, k1, n);
    b.branch(more, body, exit);
    b.switch_to_block(exit);
    let (_, total) = b.phi(F, &[(entry, starts[0]), (body, total)]);
    let outputs: Vec<_> = starts
        .iter()
        .zip(updates)
        .map(|(&start, end)| b.phi(F, &[(entry, start), (body, end)]).1)
        .collect();
    let answer = outputs
        .into_iter()
        .fold(total, |a, x| b.binop(Opcode::FAdd, STRICT, a, x));
    b.ret(&[answer]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    for n in [0, 1, 2, 19] {
        let after = diff_check_pipeline(
            &m,
            &pipeline(target),
            id,
            &[InterpValue::i64(n), InterpValue::f64(0.035)],
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(id).unwrap();
        assert!(contains(f, Opcode::VecReduceAdd, F));
        assert!(contains(f, Opcode::Phi, TypeId::V128_F64));
    }
}

// Sum selected measurement records, skipping a rejected range. The
// threshold controls two independent conditional accumulators.
#[test]
fn filtered_records_keep_skips_and_zero_iteration_exit() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let id = mb.declare_function("filtered", vec![I, F], vec![F], CallingConv::Rust);
    let mut b = mb.build_function(id);
    let n = b.param(0);
    let cutoff = b.param(1);
    let slot = b.create_slot(128, 8);
    let [entry, h, scan, reject, accept, update, latch, exit] =
        std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let ptr = b.addr_of_slot(slot);
    let z = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let two = b.const_int(I, 2);
    let three = b.const_int(I, 3);
    let zero = b.const_float_bits(F, 0);
    let threshold = b.const_float_bits(F, 3.0f64.to_bits() as u128);
    for i in 0..16 {
        let off = b.const_int(I, i * 8);
        let p = b.ptr_offset(ptr, off);
        let data = b.const_float_bits(F, ((i as f64 + 1.0) * 0.25).to_bits() as u128);
        b.store(p, data, 8);
    }
    b.jump(h);
    b.switch_to_block(h);
    let (ii, i) = b.phi(I, &[(entry, z)]);
    let (ai, a) = b.phi(F, &[(entry, zero)]);
    let (ci, c) = b.phi(F, &[(entry, zero)]);
    let more = b.icmp(ICmpPred::Ult, i, n);
    b.branch(more, scan, exit);
    b.switch_to_block(scan);
    let next = b.add(i, one);
    let base = b.binop(Opcode::Shl, STRICT, i, two);
    let [x, y, u, v] = [z, one, two, three].map(|k| {
        let index = if k == z { base } else { b.add(base, k) };
        let off = b.binop(Opcode::Shl, STRICT, index, three);
        let p = b.ptr_offset(ptr, off);
        b.load(p, F, 8)
    });
    let score = b.binop(Opcode::FMul, STRICT, x, y);
    let skip = b.fcmp(FCmpPred::Ogt, score, cutoff);
    b.branch(skip, reject, accept);
    b.switch_to_block(reject);
    b.add_phi_incoming(ii, reject, next);
    b.add_phi_incoming(ai, reject, a);
    b.add_phi_incoming(ci, reject, c);
    b.jump(h);
    b.switch_to_block(accept);
    let test = b.fcmp(FCmpPred::Olt, score, threshold);
    b.branch(test, update, latch);
    b.switch_to_block(update);
    let ua = b.binop(Opcode::FAdd, STRICT, a, u);
    let uc = b.binop(Opcode::FSub, STRICT, c, v);
    b.jump(latch);
    b.switch_to_block(latch);
    let (_, aa) = b.phi(F, &[(accept, a), (update, ua)]);
    let (_, cc) = b.phi(F, &[(accept, c), (update, uc)]);
    b.add_phi_incoming(ii, latch, next);
    b.add_phi_incoming(ai, latch, aa);
    b.add_phi_incoming(ci, latch, cc);
    b.jump(h);
    b.switch_to_block(exit);
    let value = b.binop(Opcode::FAdd, STRICT, a, c);
    b.ret(&[value]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    for (n, limit) in [
        (0, 0.0),
        (1, 1.0),
        (4, 0.0),
        (4, 1.0),
        (4, 99.0),
        (4, f64::NAN),
    ] {
        let after = diff_check_pipeline(
            &m,
            &pipeline(target),
            id,
            &[InterpValue::i64(n), InterpValue::f64(limit)],
            InterpConfig::default(),
        )
        .unwrap();
        assert!(contains(after.defined_func(id).unwrap(), Opcode::Select, F));
    }
}

#[path = "grid_tests.rs"]
mod grid_tests;

// Two strict chains have different scalar seeds and a horizontal add.
// An intermediate also leaves the block, constraining the extract schedule.
#[test]
fn slp_pairs_strict_lanes_and_preserves_external_users() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = ModuleBuilder::new(target);
    let id = m.declare_function("two_chains", vec![F, F], vec![F], CallingConv::Rust);
    let mut b = m.build_function(id);
    let [pre, h, exit] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(pre);
    let [zero, one, limit] = [0, 1, 11].map(|n| b.const_int(I, n));
    let c = b.const_float_bits(F, 0.975f64.to_bits().into());
    let (x, y) = (b.param(0), b.param(1));
    b.jump(h);
    b.switch_to_block(h);
    let (ii, i) = b.phi(I, &[(pre, zero)]);
    let (ap, a) = b.phi(F, &[(pre, x)]);
    let (bp, d) = b.phi(F, &[(pre, y)]);
    let mut lanes = [a, d];
    for _ in 0..6 {
        for (k, seed) in [x, y].into_iter().enumerate() {
            let t = b.binop(Opcode::FMul, STRICT, lanes[k], c);
            lanes[k] = b.binop(Opcode::FSub, STRICT, t, seed);
        }
    }
    let add = b.binop(Opcode::FAdd, STRICT, lanes[0], lanes[1]);
    let next = b.add(i, one);
    b.add_phi_incoming(ii, h, next);
    b.add_phi_incoming(ap, h, lanes[0]);
    b.add_phi_incoming(bp, h, lanes[1]);
    let more = b.icmp(ICmpPred::Ult, next, limit);
    b.branch(more, h, exit);
    b.switch_to_block(exit);
    let out = b.binop(Opcode::FSub, STRICT, add, lanes[1]);
    b.ret(&[out]);
    b.finish();
    let module = m.finish();
    verify_module(&module).unwrap();
    for op in [Opcode::ConstPoison, Opcode::ConstUndef] {
        let mut invalid = module.clone();
        let f = invalid.defined_func_mut(id).unwrap();
        let source = f.value_meta(c).unwrap().def as usize;
        f.insts[source].op = op;
        f.insts[source].ops_start = 0;
        let mut analyses = FunctionAnalysisCache::default();
        FpLoops
            .run(
                f,
                None,
                &OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                &mut analyses,
            )
            .unwrap();
        assert!(!contains(f, Opcode::FSub, TypeId::V128_F64));
        verify_module(&invalid).unwrap();
    }
    for (x, y) in [(0.125, -64.5), (-0., 0.), (1e-278, 1e218)] {
        let after = crate::fuzz::diff_check_pass(
            &module,
            &FpLoops,
            id,
            &[InterpValue::f64(x), InterpValue::f64(y)],
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        assert!(contains(
            after.defined_func(id).unwrap(),
            Opcode::FSub,
            TypeId::V128_F64
        ));
    }
}

#[test]
fn only_comparison_consumers_ignore_zero_and_nan_signs() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for expose in [false, true] {
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("magnitude", vec![F], vec![F], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let x = b.param(0);
        let zero = b.const_float_bits(F, 0);
        let neg = b.unop(Opcode::FNeg, STRICT, x);
        let sign = b.fcmp(FCmpPred::Olt, x, zero);
        let mag = b.select(sign, neg, x);
        let pos = b.fcmp(FCmpPred::Ogt, mag, zero);
        let z = b.select(pos, zero, if expose { mag } else { x });
        b.ret(&[z]);
        b.finish();
        let m = mb.finish();
        let mut after = m.clone();
        let f = after.defined_func_mut(id).unwrap();
        assert_eq!(strict_vec::fold_fcmp_abs(f, &[bb]), !expose);
        verify_module(&after).unwrap();
        for v in [-2., -0., 0., f64::INFINITY, -f64::NAN] {
            crate::fuzz::diff_check_module(
                &m,
                &after,
                id,
                &[InterpValue::f64(v)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn batches_multi_block_fp_recurrences_strictly() {
    use {FCmpPred as Fc, ICmpPred as Ic, Opcode as Op};
    let (target, s) = (TargetSpec::parse("aarch64-apple-darwin").unwrap(), STRICT);
    for (store, direct) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("sph", vec![I, F], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let (n, off, slot) = (b.param(0), b.param(1), b.create_slot(8, 8));
        let [en, out, h, g2, body, arm, lt, er, ex, jn, dn] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(en);
        let ptr = b.addr_of_slot(slot);
        let [z, o, m3, s2, lim] = [0, 1, 3, 2, 8].map(|k| b.const_int(I, k));
        let [fz, f1, f2, f4] =
            [0.0f64, 1., 2., 4.].map(|x| b.const_float_bits(F, x.to_bits() as u128));
        let enter = b.icmp(Ic::Slt, z, n);
        b.branch(enter, out, dn);
        b.switch_to_block(out);
        let ((ii, i), (ai, acc)) = (b.phi(I, &[(en, z)]), b.phi(I, &[(en, z)]));
        let i1 = b.add(i, o);
        let col = b.binop(Op::And, s, i, m3);
        let col_f = b.cast(Op::SIToFP, col, F);
        let x_off = b.binop(Op::FDiv, s, col_f, f4);
        let fx = b.binop(Op::FAdd, s, x_off, off);
        let row = b.binop(Op::LShr, s, i, s2);
        let row_f = b.cast(Op::SIToFP, row, F);
        let fy = b.binop(Op::FDiv, s, row_f, f4);
        b.jump(h);
        b.switch_to_block(h);
        let ((ki, k), (xi, x), (yi, y), (zi, zv)) = (
            b.phi(I, &[(out, z)]),
            b.phi(F, &[(out, fx)]),
            b.phi(F, &[(out, fy)]),
            b.phi(F, &[(out, fy)]),
        );
        let yy = b.binop(Op::FMul, s, y, y);
        let xx = b.binop(Op::FMul, s, x, x);
        let xy_sq = b.binop(Op::FAdd, s, xx, yy);
        let rxy = b.unop(Op::FSqrt, s, xy_sq);
        let zz = b.binop(Op::FMul, s, zv, zv);
        let radial_sq = b.binop(Op::FMul, s, rxy, rxy);
        let radius_sq = b.binop(Op::FAdd, s, radial_sq, zz);
        let r = b.unop(Op::FSqrt, s, radius_sq);
        let outside = b.fcmp(Fc::Ogt, r, f2);
        b.branch(outside, if direct { jn } else { er }, g2);
        b.switch_to_block(g2);
        let at_origin = b.fcmp(Fc::Oeq, r, fz);
        b.branch(at_origin, if direct { jn } else { er }, body);
        b.switch_to_block(body);
        let (c0, s0) = (b.binop(Op::FDiv, s, zv, r), b.binop(Op::FDiv, s, rxy, r));
        let project = b.fcmp(Fc::Ogt, rxy, fz);
        b.branch(project, arm, lt);
        b.switch_to_block(arm);
        let (p0, q0) = (b.binop(Op::FDiv, s, x, rxy), b.binop(Op::FDiv, s, y, rxy));
        b.jump(lt);
        b.switch_to_block(lt);
        let (p, q) = (
            b.phi(F, &[(body, f1), (arm, p0)]).1,
            b.phi(F, &[(body, fz), (arm, q0)]).1,
        );
        let twice_cos = b.binop(Op::FMul, s, f2, c0);
        let sin_sq = b.binop(Op::FMul, s, s0, s0);
        let cos_sq = b.binop(Op::FMul, s, c0, c0);
        let (c1, s1) = (
            b.binop(Op::FSub, s, cos_sq, sin_sq),
            b.binop(Op::FMul, s, twice_cos, s0),
        );
        let r2 = b.binop(Op::FMul, s, r, r);
        let phase = b.binop(Op::FAdd, s, c1, s1);
        let dz = b.binop(Op::FMul, s, r2, phase);
        let dy = b.binop(Op::FMul, s, r2, q);
        let dx = b.binop(Op::FMul, s, r2, p);
        let (nx, ny, nz) = (
            b.binop(Op::FAdd, s, dx, fx),
            b.binop(Op::FAdd, s, dy, fy),
            b.binop(Op::FAdd, s, dz, fy),
        );
        if store {
            b.store(ptr, nz, 8);
        }
        let k1 = b.add(k, o);
        for (pi, v) in [(ki, k1), (xi, nx), (yi, ny), (zi, nz)] {
            b.add_phi_incoming(pi, lt, v);
        }
        let iterate = b.icmp(Ic::Slt, k1, lim);
        b.branch(iterate, h, if direct { jn } else { ex });
        for edge in [er, ex] {
            b.switch_to_block(edge);
            if direct {
                b.unreachable();
            } else {
                b.jump(jn);
            }
        }
        b.switch_to_block(jn);
        let steps = if direct {
            b.phi(I, &[(h, k), (g2, k), (lt, k1)]).1
        } else {
            b.phi(I, &[(er, k), (ex, k1)]).1
        };
        let shifted = b.mul(acc, lim);
        let acc1 = b.add(shifted, steps);
        b.add_phi_incoming(ii, jn, i1);
        b.add_phi_incoming(ai, jn, acc1);
        let next_point = b.icmp(Ic::Slt, i1, n);
        b.branch(next_point, out, dn);
        b.switch_to_block(dn);
        let res = b.phi(I, &[(en, z), (jn, acc1)]).1;
        b.ret(&[res]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        if !store {
            // At the origin the second guard always exits. A caller may
            // pass an undefined operand used only in the skipped update.
            let mut guarded = m.clone();
            let f = guarded.defined_func_mut(id).unwrap();
            for (result, index, replacement) in [(fx, 1, fz), (twice_cos, 0, off)] {
                let inst = f.insts[f.value_meta(result).unwrap().def as usize];
                f.operand_pool[inst.ops_start as usize + index] = replacement.raw();
            }
            verify_module(&guarded).unwrap();
            for arg in [InterpValue::Poison(F), InterpValue::Undef(F)] {
                let args = [InterpValue::i64(1), arg];
                let run = |m: &Module| {
                    wz_ir::Interpreter::new(m, InterpConfig::default())
                        .run(id, &args)
                        .unwrap()
                        .status
                };
                let expected = wz_ir::InterpStatus::Returned(vec![InterpValue::i64(0)]);
                assert_eq!(run(&guarded), expected);
                let mut after = guarded.clone();
                let f = after.defined_func_mut(id).unwrap();
                FpLoops
                    .run(
                        f,
                        None,
                        &OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                        &mut FunctionAnalysisCache::new(),
                    )
                    .unwrap();
                verify_module(&after).unwrap();
                assert_eq!(run(&after), expected);
            }
            // A masked-off lane still executes arithmetic. Reject both
            // direct guard inputs and values used to build the next lane.
            for input in [f2, f4] {
                for op in [Op::ConstUndef, Op::ConstPoison] {
                    let mut bad = m.clone();
                    let f = bad.defined_func_mut(id).unwrap();
                    let idx = f.value_meta(input).unwrap().def as usize;
                    f.insts[idx].op = op;
                    f.insts[idx].ops_start = 0;
                    FpLoops
                        .run(
                            f,
                            None,
                            &OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                            &mut FunctionAnalysisCache::default(),
                        )
                        .unwrap();
                    assert!(!contains(f, Op::FSqrt, TypeId::V128_F64));
                    verify_module(&bad).unwrap();
                }
            }
        }
        for (n, g) in [
            (0, 0.25),
            (1, 0.),
            (2, -0.),
            (3, 0.25),
            (5, f64::NAN),
            (9, f64::INFINITY),
        ] {
            let a = diff_check_pipeline(
                &m,
                &pipeline(target),
                id,
                &[InterpValue::i64(n), InterpValue::f64(g)],
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(
                contains(a.defined_func(id).unwrap(), Op::FSqrt, TypeId::V128_F64),
                !store
            );
        }
    }
    check_state_exit(false, false);
}

#[test]
fn top_tested_state_exit_cannot_skip_header_side_effects() {
    check_state_exit(true, false);
    check_state_exit(true, true);
}

fn check_state_exit(top: bool, effect: bool) {
    use {FCmpPred as Fc, ICmpPred as Ic, Opcode as Op};
    let (target, s) = (TargetSpec::parse("aarch64-apple-darwin").unwrap(), STRICT);
    let mut mb = ModuleBuilder::new(target);
    let id = mb.declare_function("march", vec![I, F], vec![F], CallingConv::Rust);
    let mut b = mb.build_function(id);
    let (n, off) = (b.param(0), b.param(1));
    let [en, out, h, g2, lt, tr, er, ex, jn, dn] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(en);
    let ([z, o, m7], [z32, o32, l32]) = (
        [0, 1, 7].map(|k| b.const_int(I, k)),
        [0, 1, 16].map(|k| b.const_int(TypeId::I32, k)),
    );
    let [fz, f1, f3, fe, f10] =
        [0.0f64, 1., 3., 0.05, 10.].map(|x| b.const_float_bits(F, x.to_bits() as u128));
    let enter = b.icmp(Ic::Slt, z, n);
    b.branch(enter, out, dn);
    b.switch_to_block(out);
    let ((ii, i), (ai, acc)) = (b.phi(I, &[(en, z)]), b.phi(F, &[(en, fz)]));
    let i1 = b.add(i, o);
    let col = b.binop(Op::And, s, i, m7);
    let col_f = b.cast(Op::SIToFP, col, F);
    let offset_sq = b.binop(Op::FDiv, s, col_f, f10);
    let cx = b.binop(Op::FAdd, s, offset_sq, off);
    let cx_sq = b.binop(Op::FMul, s, cx, cx);
    let length_sq = b.binop(Op::FAdd, s, cx_sq, f1);
    let len = b.unop(Op::FSqrt, s, length_sq);
    b.jump(h);
    b.switch_to_block(h);
    let ((ki, k), (ti, t)) = (b.phi(TypeId::I32, &[(out, z32)]), b.phi(F, &[(out, fz)]));
    if top {
        if effect {
            let slot = b.create_slot(8, 8);
            let ptr = b.addr_of_slot(slot);
            b.store(ptr, t, 8);
        }
        let iterate = b.icmp(Ic::Slt, k, l32);
        b.branch(iterate, ex, jn);
        b.switch_to_block(ex);
    }
    let k1 = b.add(k, o32);
    let unit_t = b.binop(Op::FDiv, s, t, len);
    let scaled_x = b.binop(Op::FMul, s, cx, t);
    let (px, dz) = (
        b.binop(Op::FDiv, s, scaled_x, len),
        b.binop(Op::FSub, s, unit_t, f3),
    );
    let dz_sq = b.binop(Op::FMul, s, dz, dz);
    let px_sq = b.binop(Op::FMul, s, px, px);
    let dist_sq = b.binop(Op::FAdd, s, px_sq, dz_sq);
    let dist = b.unop(Op::FSqrt, s, dist_sq);
    let d = b.binop(Op::FSub, s, dist, f1);
    let hit = b.fcmp(Fc::Olt, d, fe);
    b.branch(hit, if top { jn } else { er }, g2);
    b.switch_to_block(g2);
    let too_far = b.fcmp(Fc::Ogt, t, f10);
    b.branch(too_far, tr, lt);
    b.switch_to_block(lt);
    let t1 = b.binop(Op::FAdd, s, t, d);
    b.add_phi_incoming(ki, lt, k1);
    b.add_phi_incoming(ti, lt, t1);
    if top {
        b.jump(h);
    } else {
        let iterate = b.icmp(Ic::Slt, k1, l32);
        b.branch(iterate, h, ex);
    }
    b.switch_to_block(tr);
    b.jump(er);
    b.switch_to_block(er);
    b.jump(jn);
    if !top {
        b.switch_to_block(ex);
        b.jump(jn);
    }
    b.switch_to_block(jn);
    let final_t = if top {
        t
    } else {
        b.phi(F, &[(er, t), (ex, t1)]).1
    };
    let acc1 = b.binop(Op::FAdd, s, acc, final_t);
    b.add_phi_incoming(ii, jn, i1);
    b.add_phi_incoming(ai, jn, acc1);
    let next_point = b.icmp(Ic::Slt, i1, n);
    b.branch(next_point, out, dn);
    b.switch_to_block(dn);
    let res = b.phi(F, &[(en, fz), (jn, acc1)]).1;
    b.ret(&[res]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    for (n, g) in [
        (0, 0.1),
        (1, -0.),
        (3, 0.2),
        (5, f64::NAN),
        (7, f64::INFINITY),
    ] {
        let a = diff_check_pipeline(
            &m,
            &pipeline(target),
            id,
            &[InterpValue::i64(n), InterpValue::f64(g)],
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(
            contains(a.defined_func(id).unwrap(), Op::VecSelect, TypeId::V128_F64),
            !effect
        );
    }
}

#[test]
fn folds_abs_through_single_add_or_sub_only_for_comparisons() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let count_op = |f: &Function, op: Opcode| {
        f.insts
            .iter()
            .zip(&f.inst_links)
            .filter(|(i, l)| l.block.is_valid() && i.op == op && f.value_type(i.result) == Some(F))
            .count()
    };
    let inputs = [
        (-0.0, -0.0),
        (-0.0, 0.0),
        (0.0, -0.0),
        (0.0, 0.0),
        (-2.5, 1.5),
        (-f64::INFINITY, 1.0),
        (-f64::NAN, 0.0),
        (0.0, f64::NAN),
        (-f64::NAN, f64::NAN),
    ];

    // Folding through one strict FAdd or FSub with multiple FCmp users
    // (including a direct FCmp on one select) preserves exact comparison results.
    for op in [Opcode::FAdd, Opcode::FSub] {
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("sum_mag", vec![F, F], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let (x, y) = (b.param(0), b.param(1));
        let zero = b.const_float_bits(F, 0);
        let eps = b.const_float_bits(F, 0.5f64.to_bits().into());
        let one = b.const_int(I, 1);
        let two = b.const_int(I, 2);
        let nx = b.unop(Opcode::FNeg, STRICT, x);
        let sx = b.fcmp(FCmpPred::Olt, x, zero);
        let mx = b.select(sx, nx, x);
        let ny = b.unop(Opcode::FNeg, STRICT, y);
        let sy = b.fcmp(FCmpPred::Ule, y, zero);
        let my = b.select(sy, ny, y);
        let comb = b.binop(op, STRICT, mx, my);
        let c0 = b.fcmp(FCmpPred::Olt, comb, eps);
        let c1 = b.fcmp(FCmpPred::Oeq, comb, zero);
        let c2 = b.fcmp(FCmpPred::Ogt, mx, zero);
        let b0 = b.cast(Opcode::ZExt, c0, I);
        let z1 = b.cast(Opcode::ZExt, c1, I);
        let z2 = b.cast(Opcode::ZExt, c2, I);
        let b1 = b.binop(Opcode::Shl, STRICT, z1, one);
        let b2 = b.binop(Opcode::Shl, STRICT, z2, two);
        let sum01 = b.add(b0, b1);
        let out = b.add(sum01, b2);
        b.ret(&[out]);
        b.finish();
        let m = mb.finish();
        let mut after = m.clone();
        let f = after.defined_func_mut(id).unwrap();
        assert!(strict_vec::fold_fcmp_abs(f, &[bb]));
        assert_eq!(count_op(f, Opcode::FAbs), 2);
        assert_eq!(count_op(f, Opcode::Select), 0);
        verify_module(&after).unwrap();
        for (vx, vy) in inputs {
            crate::fuzz::diff_check_module(
                &m,
                &after,
                id,
                &[InterpValue::f64(vx), InterpValue::f64(vy)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }

    // Any escape (return, FDiv, Bitcast, Store, second FAdd hop, second
    // escaping bridge) or a disallowed op (FMul) must block folding.
    #[derive(Copy, Clone, Eq, PartialEq)]
    enum Reject {
        Ret,
        FDiv,
        Bitcast,
        Store,
        TwoHop,
        FMul,
        SecondBridge,
    }
    for kind in [
        Reject::Ret,
        Reject::FDiv,
        Reject::Bitcast,
        Reject::Store,
        Reject::TwoHop,
        Reject::FMul,
        Reject::SecondBridge,
    ] {
        let mut mb = ModuleBuilder::new(target);
        let ret_ty = if kind == Reject::Ret { F } else { I };
        let id = mb.declare_function("escape", vec![F, F], vec![ret_ty], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let slot = b.create_slot(8, 8);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let (x, y) = (b.param(0), b.param(1));
        let zero = b.const_float_bits(F, 0);
        let one_f = b.const_float_bits(F, 1.0f64.to_bits().into());
        let nx = b.unop(Opcode::FNeg, STRICT, x);
        let sx = b.fcmp(FCmpPred::Olt, x, zero);
        let mx = b.select(sx, nx, x);
        let ny = b.unop(Opcode::FNeg, STRICT, y);
        let sy = b.fcmp(FCmpPred::Olt, y, zero);
        let my = b.select(sy, ny, y);
        let op = if kind == Reject::FMul {
            Opcode::FMul
        } else {
            Opcode::FAdd
        };
        let comb = b.binop(op, STRICT, mx, my);
        let cmp = b.fcmp(FCmpPred::Olt, comb, one_f);
        match kind {
            Reject::Ret => {
                b.ret(&[comb]);
            }
            Reject::FDiv => {
                let inv = b.binop(Opcode::FDiv, STRICT, one_f, comb);
                let neg_inv = b.fcmp(FCmpPred::Olt, inv, zero);
                let out = b.cast(Opcode::ZExt, neg_inv, I);
                b.ret(&[out]);
            }
            Reject::Bitcast => {
                let bits = b.cast(Opcode::Bitcast, comb, I);
                b.ret(&[bits]);
            }
            Reject::Store => {
                let ptr = b.addr_of_slot(slot);
                b.store(ptr, comb, 8);
                let out = b.cast(Opcode::ZExt, cmp, I);
                b.ret(&[out]);
            }
            Reject::TwoHop => {
                let comb2 = b.binop(Opcode::FAdd, STRICT, comb, zero);
                let cmp2 = b.fcmp(FCmpPred::Olt, comb2, one_f);
                let out = b.cast(Opcode::ZExt, cmp2, I);
                b.ret(&[out]);
            }
            Reject::FMul => {
                let out = b.cast(Opcode::ZExt, cmp, I);
                b.ret(&[out]);
            }
            Reject::SecondBridge => {
                let diff = b.binop(Opcode::FSub, STRICT, mx, my);
                let bits = b.cast(Opcode::Bitcast, diff, I);
                let flag = b.cast(Opcode::ZExt, cmp, I);
                let out = b.add(bits, flag);
                b.ret(&[out]);
            }
        }
        b.finish();
        let m = mb.finish();
        let mut after = m.clone();
        let f = after.defined_func_mut(id).unwrap();
        assert!(!strict_vec::fold_fcmp_abs(f, &[bb]));
        assert_eq!(count_op(f, Opcode::FAbs), 0);
        verify_module(&after).unwrap();
    }

    // Partial escape: mx escapes directly while my only feeds FAdd -> FCmp;
    // only my folds so mx's -0.0 / -NaN sign remains intact.
    let mut mb = ModuleBuilder::new(target);
    let id = mb.declare_function("partial", vec![F, F], vec![F], CallingConv::Rust);
    let mut b = mb.build_function(id);
    let bb = b.create_block();
    b.switch_to_block(bb);
    let (x, y) = (b.param(0), b.param(1));
    let zero = b.const_float_bits(F, 0);
    let one_f = b.const_float_bits(F, 1.0f64.to_bits().into());
    let nx = b.unop(Opcode::FNeg, STRICT, x);
    let sx = b.fcmp(FCmpPred::Olt, x, zero);
    let mx = b.select(sx, nx, x);
    let ny = b.unop(Opcode::FNeg, STRICT, y);
    let sy = b.fcmp(FCmpPred::Olt, y, zero);
    let my = b.select(sy, ny, y);
    let comb = b.binop(Opcode::FAdd, STRICT, mx, my);
    let small = b.fcmp(FCmpPred::Olt, comb, one_f);
    let out = b.select(small, mx, one_f);
    b.ret(&[out]);
    b.finish();
    let m = mb.finish();
    let mut after = m.clone();
    let f = after.defined_func_mut(id).unwrap();
    assert!(strict_vec::fold_fcmp_abs(f, &[bb]));
    assert_eq!(count_op(f, Opcode::FAbs), 1);
    assert_eq!(count_op(f, Opcode::Select), 2);
    verify_module(&after).unwrap();
    for (vx, vy) in inputs {
        crate::fuzz::diff_check_module(
            &m,
            &after,
            id,
            &[InterpValue::f64(vx), InterpValue::f64(vy)],
            InterpConfig::default(),
        )
        .unwrap();
    }
}

#[path = "recurrence/tests.rs"]
mod multiple;
