use super::*;
use crate::fuzz::diff_check_pass;
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TrapCode, verify_module};
use wz_target::TargetSpec;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Valid,
    DistantStart,
    DoubleStep,
    NoLimitProof,
    OtherLength,
    ExtraCursorUse,
    InternalPhi,
    ExitComparison,
}

fn exercise(shape: Shape) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let id = mb.declare_function(
        "compact",
        vec![TypeId::I64; 4],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut b = mb.build_function(id);
    let [start, end, len, cut] = [0, 1, 2, 3].map(|k| b.param(k));
    let [
        gate,
        ph,
        header,
        body,
        choice,
        check,
        write,
        latch,
        exit,
        done,
        reject,
        bad_scan,
        bad_write,
        bad_final,
    ] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(gate);
    let one = b.const_int(TypeId::I64, 1);
    let two = b.const_int(TypeId::I64, 2);
    let limit = if shape == Shape::NoLimitProof {
        cut
    } else {
        end
    };
    let guarded = b.icmp(ICmpPred::Ult, limit, len);
    b.branch(guarded, ph, reject);
    b.switch_to_block(reject);
    b.ret(&[len]);
    b.switch_to_block(ph);
    b.jump(header);
    b.switch_to_block(header);
    let (cursor_id, cursor) = b.phi(TypeId::I64, &[]);
    let (scan_id, scan) = b.phi(TypeId::I64, &[]);
    let run = b.icmp(ICmpPred::Slt, scan, end);
    b.branch(run, body, exit);
    b.switch_to_block(body);
    let next = b.add(scan, one);
    let ok = b.icmp(ICmpPred::Ult, scan, len);
    b.branch(ok, choice, bad_scan);
    b.switch_to_block(choice);
    let take = b.icmp(ICmpPred::Slt, scan, cut);
    b.branch(take, check, latch);
    b.switch_to_block(check);
    let write_limit = if shape == Shape::OtherLength {
        cut
    } else {
        len
    };
    let inbounds = b.icmp(ICmpPred::Ult, cursor, write_limit);
    b.branch(inbounds, write, bad_write);
    b.switch_to_block(write);
    let step = if shape == Shape::DoubleStep { two } else { one };
    let moved = b.add(cursor, step);
    b.jump(latch);
    b.switch_to_block(latch);
    let (_, merged) = b.phi(TypeId::I64, &[(choice, cursor), (write, moved)]);
    if shape == Shape::InternalPhi {
        // Moving next to the end of the latch would break dominance on choice -> latch.
        b.phi(TypeId::I64, &[(choice, next), (write, moved)]);
    }
    b.jump(header);
    let init = if shape == Shape::DistantStart {
        cut
    } else {
        start
    };
    b.add_phi_incoming(cursor_id, ph, init);
    b.add_phi_incoming(cursor_id, latch, merged);
    b.add_phi_incoming(scan_id, ph, start);
    b.add_phi_incoming(scan_id, latch, next);
    b.switch_to_block(exit);
    let exit_limit = if shape == Shape::ExitComparison {
        cut
    } else {
        len
    };
    let ok = b.icmp(ICmpPred::Ult, cursor, exit_limit);
    b.branch(ok, done, bad_final);
    b.switch_to_block(done);
    let result = b.add(scan, cursor);
    b.ret(&[result]);
    b.switch_to_block(bad_final);
    // The diagnostic after normal exit must use the merged cursor.
    b.add(cursor, one);
    if shape == Shape::ExitComparison {
        // On normal exit the header test is false. Reusing the last entered
        // iteration's true result would turn this division into an error.
        let zero = b.const_int(TypeId::I64, 0);
        let divisor = b.select(run, zero, one);
        b.udiv(one, divisor);
    }
    b.trap(TrapCode::BoundsCheck);
    b.switch_to_block(bad_scan);
    if shape == Shape::ExtraCursorUse {
        b.jump(bad_final);
    } else {
        b.trap(TrapCode::BoundsCheck);
    }
    b.switch_to_block(bad_write);
    b.trap(TrapCode::BoundsCheck);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    for args in [
        [0, 9, 10, 4],
        [0, 9, 10, 0],
        [0, 9, 10, 12],
        [9, 9, 10, 2],
        [11, 9, 10, 8],
        [0, 10, 10, 4],
        [-1, 2, 3, 0],
        [-7, -2, -1, -5],
        [1, -2, -1, 1],
        [i64::MAX - 2, i64::MAX, -1, i64::MAX],
        [i64::MIN, i64::MIN + 3, -1, 0],
    ] {
        let after = diff_check_pass(
            &m,
            &LoopBceVersionPass,
            id,
            &args.map(InterpValue::i64),
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(id).unwrap();
        assert_eq!(
            f.blocks.len() > m.defined_func(id).unwrap().blocks.len(),
            matches!(shape, Shape::Valid | Shape::InternalPhi),
            "{shape:?} {args:?}"
        );
    }
}
#[test]
fn preserves_checked_ranges_and_final_values() {
    exercise(Shape::Valid);
    exercise(Shape::InternalPhi);
}
#[test]
fn preserves_final_header_test_in_exit_diagnostic() {
    exercise(Shape::ExitComparison);
}
#[test]
fn requires_unit_updates_matching_checks_and_dominance() {
    for shape in [
        Shape::DistantStart,
        Shape::DoubleStep,
        Shape::NoLimitProof,
        Shape::OtherLength,
        Shape::ExtraCursorUse,
    ] {
        exercise(shape)
    }
}
