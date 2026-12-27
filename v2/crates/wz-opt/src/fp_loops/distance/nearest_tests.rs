use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::{OptLevel, TargetSpec};

#[test]
fn first_minimum_survives_ties_nan_and_failed_updates() {
    use Opcode::*;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (straight, len, expected) in [
        (false, 6, true),
        (false, 5, false),
        (true, 6, true),
        (true, 5, false),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("choose", vec![F, F], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let [entry, head, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let limit = b.const_int(I, len);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let slot = b.create_slot(112, 8);
        let base = b.addr_of_slot(slot);
        let bound = b.param(1);
        let mut ptrs = Vec::new();
        let mut ids = Vec::new();
        for (k, x) in [f64::NAN, 1., 2., -1., 4., 2.].into_iter().enumerate() {
            ids.push(b.const_int(I, k as u128));
            for (lane, value) in [x, 0.0].into_iter().enumerate() {
                let off = b.const_int(I, (k * 16 + lane * 8) as u128);
                let ptr = b.ptr_offset(base, off);
                let c = b.const_f64(value);
                b.store(ptr, c, 8);
                ptrs.push(ptr);
            }
        }
        let off = b.const_int(I, 96);
        let ptr = b.ptr_offset(base, off);
        let arg = b.param(0);
        b.store(ptr, arg, 8);
        let point = [b.load(ptr, F, 8), b.const_f64(0.)];
        b.jump(head);
        b.switch_to_block(head);
        let (ctr, iv) = b.phi(I, &[(entry, zero)]);
        let (mut min, mut key) = (bound, zero);
        let phis = if !straight {
            let (best, m) = b.phi(F, &[(entry, bound)]);
            let (idx, k) = b.phi(I, &[(entry, zero)]);
            min = m;
            key = k;
            Some((best, idx))
        } else {
            None
        };
        let next = b.add(iv, one);
        for j in 0..if straight { len as usize } else { 1 } {
            let index = if straight {
                zero
            } else {
                b.binop(Shl, InstFlags::NONE, iv, one)
            };
            let [x, y] = [0, 1].map(|lane| {
                let ptr = if straight {
                    ptrs[j * 2 + lane]
                } else {
                    let i = if lane == 0 { index } else { b.add(index, one) };
                    let offset = b.binop(Shl, InstFlags::NONE, i, three);
                    b.ptr_offset(base, offset)
                };
                let v = b.load(ptr, F, 8);
                let d = b.binop(FSub, InstFlags::NONE, point[lane], v);
                b.binop(FMul, InstFlags::NONE, d, d)
            });
            let dist = b.binop(FAdd, InstFlags::NONE, x, y);
            let closer = b.fcmp(FCmpPred::Olt, dist, min);
            if !straight || j != 0 {
                key = b.select(closer, if straight { ids[j] } else { iv }, key);
            }
            if !straight || j + 1 != len as usize {
                min = b.select(closer, dist, min);
            }
        }
        if let Some((best, idx)) = phis {
            b.add_phi_incoming(best, head, min);
            b.add_phi_incoming(idx, head, key);
        }
        b.add_phi_incoming(ctr, head, next);
        let more = b.icmp(ICmpPred::Slt, next, limit);
        b.branch(more, head, exit);
        b.switch_to_block(exit);
        b.ret(&[key]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        let args = |x, limit| [InterpValue::f64(x), InterpValue::f64(limit)];
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &FpLoops,
            id,
            &args(0., 3.),
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let fun = after.defined_func(id).unwrap();
        assert_eq!(
            fun.block_insts(head)
                .any(|id| fun.insts[id.index()].op == VecSelect),
            expected,
            "straight={straight} len={len}"
        );
        for x in [-1., 0., 1., 2., 4., f64::INFINITY, f64::NAN] {
            for threshold in [0., 1., 10., f64::NAN] {
                diff_check_module(&m, &after, id, &args(x, threshold), InterpConfig::default())
                    .unwrap();
            }
        }
    }
}

#[test]
fn adjacent_accumulation_checks_both_lanes_and_never_crosses_a_write() {
    use Opcode::*;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (cap, clobber) in [(8, false), (7, false), (8, true)] {
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("acc", vec![I, F, F], vec![F], CallingConv::Rust);
        let mut b = m.build_function(id);
        let [entry, a, second, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let slot = b.create_slot(64, 8);
        let base = b.addr_of_slot(slot);
        let point = [b.param(1), b.param(2)];
        let [zero, one, three, bound] = [0, 1, 3, cap].map(|v| b.const_int(I, v));
        let threshold = b.const_f64(4.);
        for i in 0..8 {
            let bytes = b.const_int(I, i * 8);
            let loc = b.ptr_offset(base, bytes);
            b.store(loc, threshold, 8);
        }
        let key = b.binop(And, InstFlags::NONE, b.param(0), three);
        let low = b.binop(Shl, InstFlags::NONE, key, one);
        let ok = b.icmp(ICmpPred::Ult, low, bound);
        b.branch(ok, a, out);
        b.switch_to_block(a);
        let off = b.binop(Shl, InstFlags::NONE, low, three);
        let p = b.ptr_offset(base, off);
        let x = b.load(p, F, 8);
        let y = b.binop(FAdd, InstFlags::NONE, x, point[0]);
        b.store(p, y, 8);
        if clobber {
            b.store(p, threshold, 8);
        }
        let high = b.add(low, one);
        let ok = b.icmp(ICmpPred::Ult, high, bound);
        b.branch(ok, second, out);
        b.switch_to_block(second);
        let off = b.binop(Shl, InstFlags::NONE, high, three);
        let q = b.ptr_offset(base, off);
        let u = b.load(q, F, 8);
        let v = b.binop(FAdd, InstFlags::NONE, u, point[1]);
        b.store(q, v, 8);
        b.jump(out);
        b.switch_to_block(out);
        let off = b.binop(Shl, InstFlags::NONE, low, three);
        let loc = b.ptr_offset(base, off);
        let val = b.load(loc, F, 8);
        let eight = b.const_int(I, 8);
        let other = b.ptr_offset(loc, eight);
        let extra = b.load(other, F, 8);
        let result = b.binop(FSub, InstFlags::NONE, val, extra);
        b.ret(&[result]);
        b.finish();
        let orig = m.finish();
        let mut after = orig.clone();
        let f = after.defined_func_mut(id).unwrap();
        let graph = CfgInfo::compute(f);
        let pos = f.blocks[entry.index()].last_inst;
        let query = before(f, pos, VecSplat, V, &[point[0].raw()], 0);
        let query = before(f, pos, VecInsertLane, V, &[query.raw(), point[1].raw()], 1);
        let scan = Scan {
            base,
            point,
            bound: threshold,
            zero,
            count: 4,
            result: key,
            reverse: false,
        };
        let uses = value_use_counts(f);
        assert_eq!(
            accumulate(f, &graph, &scan, entry, query, &uses).is_some(),
            cap == 8 && !clobber
        );
        verify_module(&after).unwrap();
        for i in 0..4 {
            for x in [-0., 0.25, 111., -7.5] {
                diff_check_module(
                    &orig,
                    &after,
                    id,
                    &[
                        InterpValue::i64(i),
                        InterpValue::f64(x),
                        InterpValue::f64(-1.75),
                    ],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
