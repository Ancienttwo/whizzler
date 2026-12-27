//! Exact two's-complement `Sub` cancellation identities for [`super::InstCombinePass`].
//!
//! All rewrites here hold unconditionally in modular `2^W` arithmetic without
//! requiring `nsw`/`nuw` flags (e.g. slice-length expressions `start - (start - w)`
//! and `(start + 2*w) - (start + w)`).

use wz_ir::{Function, InstFlags, Opcode, TypeId, ValueId};

use super::{Action, defining_inst};
use crate::passes::util::{const_int_of, mask_bits};

fn is_double_of(func: &Function, maybe_double: ValueId, x: ValueId) -> bool {
    let Some(def) = defining_inst(func, maybe_double) else {
        return false;
    };
    let ops = func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match def.op {
        Opcode::Shl => a == x && const_int_of(func, b).is_some_and(|(c, _)| c == 1),
        Opcode::Mul => {
            (a == x && const_int_of(func, b).is_some_and(|(c, _)| c == 2))
                || (b == x && const_int_of(func, a).is_some_and(|(c, _)| c == 2))
        }
        Opcode::Add => a == x && b == x,
        _ => false,
    }
}

/// Attempts exact modular two's-complement cancellation for `Sub(a, b)`.
pub(super) fn fold_sub_identities(
    func: &Function,
    res_ty: TypeId,
    bits: u8,
    a: ValueId,
    b: ValueId,
) -> Option<Action> {
    let a_def = defining_inst(func, a);
    let b_def = defining_inst(func, b);

    // 1. `a - (a - y) -> y` and `a - (a + c) -> -c` (exact mod 2^W).
    if let Some(bd) = b_def {
        let b_ops = func.inst_raw_operands(&bd);
        if b_ops.len() >= 2 {
            let bx = ValueId::new(b_ops[0]);
            let by = ValueId::new(b_ops[1]);
            if bd.op == Opcode::Sub && bx == a {
                return Some(Action::ReplaceWithValue(by));
            }
            if bd.op == Opcode::Add {
                if bx == a
                    && let Some((c, _)) = const_int_of(func, by)
                {
                    return Some(Action::ReplaceWithConst(
                        res_ty,
                        mask_bits(0u128.wrapping_sub(c), bits),
                    ));
                }
                if by == a
                    && let Some((c, _)) = const_int_of(func, bx)
                {
                    return Some(Action::ReplaceWithConst(
                        res_ty,
                        mask_bits(0u128.wrapping_sub(c), bits),
                    ));
                }
            }
        }
    }

    // 2. `(b << 1) - b -> b` and `(b * 2) - b -> b` (exact mod 2^W).
    if is_double_of(func, a, b) {
        return Some(Action::ReplaceWithValue(b));
    }

    // 3. Common-term cancellation between `Add`/`Sub` pairs:
    //    - `(x + y) - (x + z) -> y - z`
    //    - `(x - y) - (x - z) -> z - y`
    //    - `(x + c1) - (x - c2) -> c1 + c2`
    //    - `(x - c1) - (x + c2) -> -(c1 + c2)`
    if let (Some(ad), Some(bd)) = (a_def, b_def) {
        let a_ops = func.inst_raw_operands(&ad);
        let b_ops = func.inst_raw_operands(&bd);
        if a_ops.len() >= 2 && b_ops.len() >= 2 {
            let (a0, a1) = (ValueId::new(a_ops[0]), ValueId::new(a_ops[1]));
            let (b0, b1) = (ValueId::new(b_ops[0]), ValueId::new(b_ops[1]));
            match (ad.op, bd.op) {
                (Opcode::Add, Opcode::Add) => {
                    let pair = if a0 == b0 {
                        Some((a1, b1))
                    } else if a0 == b1 {
                        Some((a1, b0))
                    } else if a1 == b0 {
                        Some((a0, b1))
                    } else if a1 == b1 {
                        Some((a0, b0))
                    } else {
                        None
                    };
                    if let Some((lhs, rhs)) = pair {
                        if lhs == rhs {
                            return Some(Action::ReplaceWithConst(res_ty, 0));
                        }
                        if is_double_of(func, lhs, rhs) {
                            return Some(Action::ReplaceWithValue(rhs));
                        }
                        if let (Some((c1, _)), Some((c2, _))) =
                            (const_int_of(func, lhs), const_int_of(func, rhs))
                        {
                            return Some(Action::ReplaceWithConst(
                                res_ty,
                                mask_bits(c1.wrapping_sub(c2), bits),
                            ));
                        }
                        return Some(Action::RewriteBinaryVals {
                            op: Opcode::Sub,
                            flags: InstFlags::NONE,
                            lhs,
                            rhs,
                        });
                    }
                }
                (Opcode::Sub, Opcode::Sub) if a0 == b0 => {
                    if a1 == b1 {
                        return Some(Action::ReplaceWithConst(res_ty, 0));
                    }
                    if let (Some((c1, _)), Some((c2, _))) =
                        (const_int_of(func, a1), const_int_of(func, b1))
                    {
                        return Some(Action::ReplaceWithConst(
                            res_ty,
                            mask_bits(c2.wrapping_sub(c1), bits),
                        ));
                    }
                    return Some(Action::RewriteBinaryVals {
                        op: Opcode::Sub,
                        flags: InstFlags::NONE,
                        lhs: b1,
                        rhs: a1,
                    });
                }
                (Opcode::Add, Opcode::Sub) => {
                    let c1_val = if a0 == b0 {
                        Some(a1)
                    } else if a1 == b0 {
                        Some(a0)
                    } else {
                        None
                    };
                    if let Some(v1) = c1_val
                        && let (Some((c1, _)), Some((c2, _))) =
                            (const_int_of(func, v1), const_int_of(func, b1))
                    {
                        return Some(Action::ReplaceWithConst(
                            res_ty,
                            mask_bits(c1.wrapping_add(c2), bits),
                        ));
                    }
                }
                (Opcode::Sub, Opcode::Add) => {
                    let c2_val = if b0 == a0 {
                        Some(b1)
                    } else if b1 == a0 {
                        Some(b0)
                    } else {
                        None
                    };
                    if let Some(v2) = c2_val
                        && let (Some((c1, _)), Some((c2, _))) =
                            (const_int_of(func, a1), const_int_of(func, v2))
                    {
                        return Some(Action::ReplaceWithConst(
                            res_ty,
                            mask_bits(0u128.wrapping_sub(c1.wrapping_add(c2)), bits),
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, Opcode, TargetSpec, TypeId};
    use wz_target::OptLevel;

    use crate::fuzz::diff_check_pipeline;
    use crate::passes::{DseAdcePass, InstCombinePass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn folds_slice_length_sub_cancellation_identities() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "slice_lens",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let start = fb.param(0);
            let w = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c512 = fb.const_int(TypeId::I64, 512);
            let c1024 = fb.const_int(TypeId::I64, 1024);
            // `start - (start - 512) -> 512`
            let s_sub = fb.sub(start, c512);
            let len1 = fb.sub(start, s_sub);
            // `(start + 1024) - (start + 512) -> 512`
            let s_p1 = fb.add(start, c512);
            let s_p2 = fb.add(start, c1024);
            let len2 = fb.sub(s_p2, s_p1);
            // `(start + (w << 1)) - (start + w) -> w`
            let c1 = fb.const_int(TypeId::I64, 1);
            let w2 = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, w, c1);
            let sw1 = fb.add(start, w);
            let sw2 = fb.add(start, w2);
            let len3 = fb.sub(sw2, sw1);
            let t = fb.add(len1, len2);
            let res = fb.add(t, len3);
            fb.ret(&[res]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        for &(s, w) in &[(0i64, 512i64), (100, 17), (-1, -7), (i64::MAX, 1024)] {
            let after = diff_check_pipeline(
                &m,
                &pipe,
                fid,
                &[InterpValue::i64(s), InterpValue::i64(w)],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let subs = f
                .block_insts(wz_ir::BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Sub)
                .count();
            assert_eq!(subs, 0, "all three slice-length Sub expressions must cancel cleanly");
        }
    }
}
