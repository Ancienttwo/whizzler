//! Keep eight-byte comparisons in integer registers when the consumers only
//! observe a byte's high bit. Run before inlining duplicates the pack/unpack
//! chains, so the same cheap scalar form is available to all callers.
use super::*;

const HIGH: u128 = 0x8080_8080_8080_8080;
const LOW: u128 = 0x7f7f_7f7f_7f7f_7f7f;
const ONES: u128 = 0x0101_0101_0101_0101;

#[derive(Clone, Copy)]
enum Test {
    Negative,
    AllOnes,
    Equal(ValueId),
}

fn operand(f: &Function, v: ValueId, op: Opcode, n: usize) -> Option<ValueId> {
    let i = definition(f, v)?;
    if i.op != op || (matches!(op, Opcode::VecExtractLane | Opcode::VecInsertLane) && i.aux != 0) {
        return None;
    }
    Some(ValueId::new(*f.inst_raw_operands(i).get(n)?))
}

fn comparison(f: &Function, v: ValueId) -> Option<(ValueId, Test)> {
    use Opcode::*;
    if f.value_type(v) != Some(TypeId::I64) {
        return None;
    }
    let unpack = |v| {
        let pair = operand(f, v, VecExtractLane, 0)?;
        if f.value_type(pair) != Some(TypeId::V128_I64) {
            return None;
        }
        let bytes = operand(f, pair, Bitcast, 0)?;
        (f.value_type(bytes) == Some(TypeId::V128_I8)).then_some(bytes)
    };
    let cmp = unpack(v)?;
    let word = |n| {
        let bytes = operand(f, cmp, ICmp, n)?;
        if f.value_type(bytes) != Some(TypeId::V128_I8) {
            return None;
        }
        let pair = operand(f, bytes, Bitcast, 0)?;
        if f.value_type(pair) != Some(TypeId::V128_I64) {
            return None;
        }
        operand(f, pair, VecInsertLane, 1)
    };
    let a = word(0)?;
    let b = word(1)?;
    let pred = definition(f, cmp)?.aux;
    if pred == ICmpPred::Slt as u16 && matches!(const_int_of(f, b), Some((0, _))) {
        return Some((a, Test::Negative));
    }
    if pred != ICmpPred::Eq as u16 {
        return None;
    }
    let byte = operand(f, unpack(b)?, VecSplat, 0)?;
    let test = if matches!(const_int_of(f, byte), Some((255, _))) {
        Test::AllOnes
    } else {
        Test::Equal(byte)
    };
    Some((a, test))
}

// A count of leading or trailing bits may change by up to seven. Require
// the entire use chain to discard the sub-byte index, including after casts.
fn byte_index(
    f: &Function,
    users: &[Vec<InstId>],
    constrained: &FxHashSet<ValueId>,
    mut v: ValueId,
) -> bool {
    for _ in 0..3 {
        if constrained.contains(&v) {
            return false;
        }
        let [id] = users[v.index()].as_slice() else {
            return false;
        };
        let i = &f.insts[id.index()];
        match i.op {
            Opcode::LShr if !i.flags.contains(InstFlags::EXACT) => {
                let args = f.inst_raw_operands(i);
                return args[0] == v.raw()
                    && matches!(const_int_of(f, ValueId::new(args[1])), Some((3, _)));
            }
            Opcode::Trunc | Opcode::ZExt
                if matches!(f.value_type(i.result), Some(TypeId::I32 | TypeId::I64)) =>
            {
                v = i.result
            }
            _ => return false,
        }
    }
    false
}

fn high_bits_only(
    f: &Function,
    users: &[Vec<InstId>],
    constrained: &FxHashSet<ValueId>,
    v: ValueId,
) -> bool {
    !users[v.index()].is_empty()
        && users[v.index()].iter().all(|id| {
            let i = &f.insts[id.index()];
            let args = f.inst_raw_operands(i);
            let constant = || {
                const_int_of(f, ValueId::new(args[usize::from(args[0] == v.raw())])).map(|c| c.0)
            };
            match i.op {
                Opcode::And => constant() == Some(HIGH),
                Opcode::ICmp if i.aux == ICmpPred::Eq as u16 || i.aux == ICmpPred::Ne as u16 => {
                    constant() == Some(0)
                }
                Opcode::Ctz | Opcode::Clz => byte_index(f, users, constrained, i.result),
                _ => false,
            }
        })
}

fn lower(f: &mut Function, at: InstId, a: ValueId, test: Test) -> ValueId {
    use Opcode::*;
    let bin = |f: &mut Function, op, x: ValueId, y: ValueId| {
        value(f, at, op, TypeId::I64, &[x.raw(), y.raw()])
    };
    let hi = insert_const_int_before(f, at, TypeId::I64, HIGH);
    if matches!(test, Test::Negative) {
        return bin(f, And, a, hi);
    }
    let lo = insert_const_int_before(f, at, TypeId::I64, LOW);
    let ones = insert_const_int_before(f, at, TypeId::I64, ONES);
    if let Test::Equal(byte) = test {
        // (diff & 127) + 127 cannot carry into the next lane. Its high
        // bit is set exactly when at least one of the low seven bits differs.
        let ext = value(f, at, ZExt, TypeId::I64, &[byte.raw()]);
        let splat = bin(f, Mul, ext, ones);
        let diff = bin(f, Xor, a, splat);
        let low = bin(f, And, diff, lo);
        let sum = bin(f, Add, low, lo);
        let mismatch = bin(f, Or, sum, diff);
        let eq = bin(f, Xor, mismatch, hi);
        bin(f, And, eq, hi)
    } else {
        // A byte is 255 iff it is negative and its low seven bits plus one
        // set bit seven. Mask first to avoid carries between adjacent lanes.
        let sign = bin(f, And, a, hi);
        let low = bin(f, And, a, lo);
        let sum = bin(f, Add, low, ones);
        bin(f, And, sum, sign)
    }
}

pub(super) fn run(f: &mut Function) -> bool {
    let mut matches = Vec::new();
    for (idx, i) in f.insts.iter().enumerate() {
        if i.op == Opcode::VecExtractLane
            && f.inst_links[idx].block.is_valid()
            && let Some((a, test)) = comparison(f, i.result)
        {
            matches.push((InstId::from_usize(idx), i.result, a, test));
        }
    }
    if matches.is_empty() {
        return false;
    }
    let mut users = vec![Vec::new(); f.values.len()];
    for (idx, i) in f.insts.iter().enumerate() {
        if f.inst_links[idx].block.is_valid() {
            for_each_inst_value_use(f, i, |v| {
                if let Some(list) = users.get_mut(v.index()) {
                    list.push(InstId::from_usize(idx));
                }
            });
        }
    }
    // Intermediate bit counts can change, so preserve any declared ranges.
    let constrained: FxHashSet<_> = f.value_ranges.iter().map(|&(v, _)| v).collect();
    let mut replace = FxHashMap::default();
    for (id, v, a, test) in matches {
        if f.aux_consts.len() > usize::from(u16::MAX) - 3 {
            break;
        }
        if high_bits_only(f, &users, &constrained, v) {
            replace.insert(v, lower(f, id, a, test));
        }
    }
    batch_replace_uses(f, &replace) > 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

    #[derive(Clone, Copy)]
    enum Use {
        High,
        Whole,
        Index,
        Exact,
        Ranged,
        Count,
        Nonzero,
    }

    fn check(pred: ICmpPred, fixed: bool, usage: Use) {
        let mut m = ModuleBuilder::new(TargetSpec::host());
        let id = m.declare_function(
            "compare",
            vec![TypeId::I64, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = m.build_function(id);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let x = b.param(0);
        let byte = if fixed {
            b.const_int(TypeId::I8, 255)
        } else {
            b.param(1)
        };
        let zero = b.const_zero(TypeId::I64);
        let y = if pred == ICmpPred::Slt {
            zero
        } else {
            let s = b.vec_splat(byte, TypeId::V128_I8);
            let s = b.cast(Opcode::Bitcast, s, TypeId::V128_I64);
            b.vec_extract_lane(s, 0)
        };
        let pair = b.const_zero(TypeId::V128_I64);
        let a = b.vec_insert_lane(pair, 0, x);
        let a = b.cast(Opcode::Bitcast, a, TypeId::V128_I8);
        let c = b.vec_insert_lane(pair, 0, y);
        let c = b.cast(Opcode::Bitcast, c, TypeId::V128_I8);
        let mask = b.icmp(pred, a, c);
        let mask = b.cast(Opcode::Bitcast, mask, TypeId::V128_I64);
        let word = b.vec_extract_lane(mask, 0);
        let r = match usage {
            Use::Whole => word,
            Use::High => {
                let high = b.const_int(TypeId::I64, HIGH);
                b.binop(Opcode::And, InstFlags::NONE, word, high)
            }
            Use::Count => b.unop(Opcode::Ctz, InstFlags::NONE, word),
            Use::Nonzero => {
                let p = b.icmp(ICmpPred::Ne, word, zero);
                b.cast(Opcode::ZExt, p, TypeId::I64)
            }
            Use::Index | Use::Exact | Use::Ranged => {
                let n = b.unop(Opcode::Ctz, InstFlags::NONE, word);
                if matches!(usage, Use::Ranged) {
                    b.set_value_range(n, wz_ir::ValueRange::new(0, 64));
                }
                let n = b.cast(Opcode::Trunc, n, TypeId::I32);
                let n = b.cast(Opcode::ZExt, n, TypeId::I64);
                let shift = b.const_int(TypeId::I64, 3);
                let flags = if matches!(usage, Use::Exact) {
                    InstFlags::EXACT
                } else {
                    InstFlags::NONE
                };
                b.binop(Opcode::LShr, flags, n, shift)
            }
        };
        b.ret(&[r]);
        b.finish();
        let mut m = m.finish();
        let before = m.clone();
        verify_module(&before).unwrap();
        let changed = run(m.defined_func_mut(id).unwrap());
        assert_eq!(
            changed,
            matches!(usage, Use::High | Use::Index | Use::Nonzero)
        );
        if !changed {
            return;
        }
        verify_module(&m).unwrap();
        for x in [
            0,
            -1,
            0x0100_807f_ffff_0011,
            0x007f_8080_00ff_0000,
            i64::MIN,
            0x0101_0101_0101_0101,
        ] {
            for y in [0, 1, 127, 128, 255] {
                diff_check_module(
                    &before,
                    &m,
                    id,
                    &[InterpValue::i64(x), InterpValue::int(y, 8)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn detects_exact_bytes_without_carry_between_neighbors() {
        for usage in [Use::High, Use::Index, Use::Nonzero] {
            check(ICmpPred::Eq, false, usage);
            check(ICmpPred::Eq, true, usage);
            check(ICmpPred::Slt, false, usage);
        }
    }
    #[test]
    fn preserves_full_masks_and_bit_indices() {
        for usage in [Use::Whole, Use::Count, Use::Exact, Use::Ranged] {
            check(ICmpPred::Eq, true, usage);
        }
    }
}
