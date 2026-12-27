//! Full unrolling of a short nested scan exposes fixed bit extractions
//! and constant element offsets while retaining scalar memory order.
use super::*;
use wz_ir::InstFlags;

pub(super) fn matches(f: &Function, lp: &LoopInfo, iv: ValueId) -> bool {
    if lp.parent.is_none() || lp.blocks.len() > 4 {
        return false;
    }
    let mut shift = false;
    let mut reads = 0;
    let mut writes = 0;
    let mut divide = false;
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return false;
            }
            match i.op {
                Opcode::Load => reads += 1,
                Opcode::Store => writes += 1,
                Opcode::FDiv => divide = true,
                Opcode::LShr | Opcode::AShr => {
                    let mut amount = ValueId::new(f.inst_raw_operands(&i)[1]);
                    for _ in 0..3 {
                        if amount == iv {
                            shift = true;
                            break;
                        }
                        let Some(m) = f.value_meta(amount) else {
                            return false;
                        };
                        if m.flags.contains(ValueFlags::IS_PARAM) {
                            break;
                        }
                        let v = f.insts[m.def as usize];
                        if !matches!(v.op, Opcode::Add | Opcode::And) {
                            break;
                        }
                        let &[a, k] = f.inst_raw_operands(&v) else {
                            return false;
                        };
                        if const_int_of(f, ValueId::new(k)).is_none() {
                            break;
                        }
                        amount = ValueId::new(a);
                    }
                }
                _ => (),
            }
        }
    }
    shift && matches!((reads, writes, divide), (2, 1, false) | (1, 0, true))
}
