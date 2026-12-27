//! In an unrolled modular reduction, only the low bits reach the
//! accumulator. Combine the independent terms before mixing in the
//! accumulator and truncate once at the end of the chain.
use super::binary_args as args;
use super::*;
use crate::passes::util::{const_int_of, value_use_counts};
const I: TypeId = TypeId::I64;

fn strip(f: &Function, x: ValueId, mask: u128) -> ValueId {
    if let Some((v, k)) = args(f, x, Opcode::And)
        && const_int_of(f, k) == Some((mask, 64))
    {
        v
    } else {
        x
    }
}
fn fold(f: &mut Function, h: BlockId, phi: Inst, counts: &mut Option<Vec<u32>>) -> Option<()> {
    use Opcode::*;
    let last = incoming(f, phi, h)?;
    let (_, m) = args(f, last, And)?;
    let (mask, 64) = const_int_of(f, m)? else {
        return None;
    };
    if mask == 0 || !mask.checked_add(1)?.is_power_of_two() {
        return None;
    }
    let mut v = last;
    let mut chain = Vec::new();
    while v != phi.result {
        if chain.len() >= 16
            || def(f, v)?.op != And
            || f.inst_links[f.value_meta(v)?.def as usize].block != h
        {
            return None;
        }
        let (value, bits) = args(f, v, And)?;
        if const_int_of(f, bits)? != (mask, 64) {
            return None;
        }
        let (t, z) = args(f, value, Xor)?;
        let (mul, y) = args(f, t, Xor)?;
        let (prev, k) = args(f, mul, Mul)?;
        // Rebuilding a shared intermediate would duplicate its computation.
        let uses = counts.get_or_insert_with(|| value_use_counts(f));
        if [mul, t, value].iter().any(|id| uses[id.index()] != 1)
            || (v != last && uses[v.index()] != 1)
        {
            return None;
        }
        let pos = InstId::new(f.value_meta(v)?.def);
        chain.push((pos, k, strip(f, y, mask), z));
        v = prev;
    }
    if chain.is_empty() {
        return None;
    }
    // XOR and wrapping multiplication preserve congruence modulo 2^k.
    // The last mask restores the exact original value on every exit.
    for (pos, k, y, z) in chain.into_iter().rev() {
        let mix = before(f, pos, Xor, I, &[y.raw(), z.raw()], 0);
        let prod = before(f, pos, Mul, I, &[v.raw(), k.raw()], 0);
        v = before(f, pos, Xor, I, &[prod.raw(), mix.raw()], 0);
    }
    // If the recurrence is the only reader of its incoming state,
    // carry the unmasked bits between iterations. Keep the final AND
    // on all observable uses, including exits from this very block.
    if counts.as_ref()?[phi.result.index()] == 1 {
        let id = InstId::new(f.value_meta(phi.result)?.def);
        crate::passes::util::replace_use_in_inst(f, id, last, v);
    }
    let id = f.value_meta(last)?.def as usize;
    let ops = f.push_operands(&[v.raw(), m.raw()]);
    (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
    Some(())
}

pub(super) fn run(f: &mut Function, h: BlockId, counts: &mut Option<Vec<u32>>) -> bool {
    let phis = f
        .block_insts(h)
        .map(|id| f.insts[id.index()])
        .take_while(|i| i.op == Opcode::Phi)
        .filter(|i| i.ops_len == 4 && f.value_type(i.result) == Some(I))
        .collect::<Vec<_>>();
    phis.into_iter()
        .any(|phi| fold(f, h, phi, counts).is_some())
}
