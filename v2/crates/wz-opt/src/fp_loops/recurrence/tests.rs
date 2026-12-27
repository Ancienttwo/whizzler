use super::*;

// The first failed predicate returns the old count. The next failed
// predicate returns count+1 with the old states. The limit commits both
// new states. Mix all three observations in order, including an odd tail.
#[test]
fn preserves_multiple_outputs_and_distinct_counting_points() {
    use Opcode as Op;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (direct, wrong_state, wrong_count) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("walk", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let n = b.param(0);
        let [
            entry,
            outer,
            head,
            step,
            latch,
            early,
            late,
            merge,
            limit,
            join,
            done,
        ] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let [zero, one, cap, radix] = [0, 1, 4, 101].map(|x| b.const_int(I, x));
        let [lo, hi, delta] = [1., 8., 1.5].map(|x| b.const_f64(x));
        b.jump(outer);
        b.switch_to_block(outer);
        let (ii, i) = b.phi(I, &[(entry, zero)]);
        let (hh, h) = b.phi(I, &[(entry, zero)]);
        let next = b.add(i, one);
        let init = b.cast(Op::SIToFP, i, F);
        let init2 = b.binop(Op::FAdd, STRICT, init, lo);
        b.jump(head);
        b.switch_to_block(head);
        let (xx, x) = b.phi(F, &[(outer, init)]);
        let (yy, y) = b.phi(F, &[(outer, init2)]);
        let (kk, k) = b.phi(I, &[(outer, zero)]);
        let a = b.fcmp(FCmpPred::Olt, x, lo);
        b.branch(a, if direct { join } else { early }, step);
        b.switch_to_block(step);
        let u = b.binop(Op::FAdd, STRICT, x, delta);
        let v = b.binop(Op::FMul, STRICT, y, delta);
        let k1 = b.add(k, one);
        let stop = b.fcmp(FCmpPred::Ogt, u, hi);
        b.branch(stop, if direct { join } else { late }, latch);
        b.switch_to_block(latch);
        b.add_phi_incoming(xx, latch, u);
        b.add_phi_incoming(yy, latch, v);
        b.add_phi_incoming(kk, latch, k1);
        let again = b.icmp(ICmpPred::Slt, k1, cap);
        b.branch(again, head, if direct { join } else { limit });
        for bb in [early, late, limit] {
            b.switch_to_block(bb);
            if direct {
                b.unreachable();
            } else {
                b.jump(if bb == limit { join } else { merge });
            }
        }
        b.switch_to_block(merge);
        let mid = if direct {
            b.unreachable();
            zero
        } else {
            let counter = b
                .phi(
                    I,
                    &[(early, k), (late, if wrong_count { zero } else { k1 })],
                )
                .1;
            b.jump(join);
            counter
        };
        b.switch_to_block(join);
        let (rx, ry, rk) = if direct {
            (
                b.phi(F, &[(head, x), (step, x), (latch, u)]).1,
                b.phi(F, &[(head, y), (step, y), (latch, v)]).1,
                b.phi(I, &[(head, k), (step, k1), (latch, k1)]).1,
            )
        } else {
            (
                b.phi(F, &[(merge, if wrong_state { y } else { x }), (limit, u)])
                    .1,
                b.phi(F, &[(merge, y), (limit, v)]).1,
                b.phi(I, &[(merge, mid), (limit, k1)]).1,
            )
        };
        let mut acc = h;
        for w in [b.cast(Op::Bitcast, rx, I), b.cast(Op::Bitcast, ry, I), rk] {
            let p = b.mul(acc, radix);
            acc = b.add(p, w);
        }
        b.add_phi_incoming(hh, join, acc);
        b.add_phi_incoming(ii, join, next);
        let cont = b.icmp(ICmpPred::Slt, next, n);
        b.branch(cont, outer, done);
        b.switch_to_block(done);
        b.ret(&[acc]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut after = m.clone();
        let f = after.defined_func_mut(fid).unwrap();
        FpLoops
            .run(
                f,
                None,
                &OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                &mut FunctionAnalysisCache::new(),
            )
            .unwrap();
        assert_eq!(
            contains(f, Op::FMul, TypeId::V128_F64),
            !wrong_count && !wrong_state
        );
        verify_module(&after).unwrap();
        for count in 1..18 {
            crate::fuzz::diff_check_module(
                &m,
                &after,
                fid,
                &[InterpValue::i64(count)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
