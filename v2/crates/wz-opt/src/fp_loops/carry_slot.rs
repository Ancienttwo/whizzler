//! A load at the start of a loop can use the value just stored at
//! the end of its only backedge. Split the entry edge to keep the
//! initial read conditional. Leave every write visible to observers.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::replace_terminator_target;

pub(super) fn forward(f: &mut Function, graph: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    let head = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if head == back || graph.preds(head).len() != 2 {
        return None;
    }
    let &pre = graph.preds(head).iter().find(|&&bb| bb != back)?;
    if lp.blocks.contains(&pre) || f.blocks[pre.index()].region.is_valid() {
        return None;
    }
    let term = f.insts[f.blocks[pre.index()].last_inst.index()];
    if !matches!(term.op, Opcode::Jump | Opcode::Branch) {
        return None;
    }
    let first = f.blocks[head.index()].first_inst;
    let load = f.insts[first.index()];
    if load.op != Opcode::Load || load.flags != InstFlags::NONE {
        return None;
    }
    let ty = f.value_type(load.result)?;
    if !matches!(ty, TypeId::I64 | TypeId::I32 | TypeId::F64) {
        return None;
    }
    let &[ptr, align] = f.inst_raw_operands(&load) else {
        return None;
    };
    let end = f.blocks[back.index()].last_inst;
    if f.insts[end.index()].op != Opcode::Jump {
        return None;
    }
    let last = f.inst_links[end.index()].prev;
    if !last.is_valid() {
        return None;
    }
    let store = f.insts[last.index()];
    if store.op != Opcode::Store || store.flags != InstFlags::NONE {
        return None;
    }
    let &[dst, value, a] = f.inst_raw_operands(&store) else {
        return None;
    };
    if (dst, a) != (ptr, align) || f.value_type(ValueId::new(value))? != ty {
        return None;
    }
    let address = ValueId::new(ptr);
    let m = f.value_meta(address)?;
    if !m.flags.contains(ValueFlags::IS_PARAM)
        && lp.blocks.contains(&f.inst_links[m.def as usize].block)
    {
        return None;
    }

    let entry = f.create_block();
    replace_terminator_target(f, pre, head, entry);
    let mut b = wz_ir::FunctionBuilder::new(f);
    b.switch_to_block(entry);
    let initial = b.load(address, ty, align);
    b.jump(head);
    let ops = f.push_operands(&[entry.raw(), initial.raw(), back.raw(), value]);
    let phi = &mut f.insts[first.index()];
    phi.op = Opcode::Phi;
    phi.aux = 0;
    (phi.ops_start, phi.ops_len) = ops;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn conditional_read_is_forwarded_only_from_final_nonvolatile_write() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let ty = TypeId::I64;
        for volatile in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("read_next", vec![ty], vec![ty], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, head, update, exit, skip] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let slot = b.create_slot(8, 8);
            let ptr = b.addr_of_slot(slot);
            let n = b.param(0);
            let zero = b.const_int(ty, 0);
            let one = b.const_int(ty, 1);
            let end = b.const_int(ty, 31);
            b.store(ptr, n, 8);
            let ok = b.icmp(ICmpPred::Sge, n, zero);
            b.branch(ok, head, skip);
            b.switch_to_block(head);
            let x = b.load_with_flags(
                ptr,
                ty,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            let more = b.icmp(ICmpPred::Slt, x, end);
            b.branch(more, update, exit);
            b.switch_to_block(update);
            let next = b.add(x, one);
            b.store(ptr, next, 8);
            b.jump(head);
            b.switch_to_block(exit);
            let loaded = b.load(ptr, ty, 8);
            let result = b.add(x, loaded);
            b.ret(&[result]);
            b.switch_to_block(skip);
            b.ret(&[n]);
            b.finish();
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &m,
                &FpLoops,
                fid,
                &[InterpValue::i64(12)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(def(f, x).unwrap().op == Opcode::Phi, !volatile);
            for n in [-1, 0, 7, 30, 31, 32] {
                diff_check_module(
                    &m,
                    &after,
                    fid,
                    &[InterpValue::i64(n)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
