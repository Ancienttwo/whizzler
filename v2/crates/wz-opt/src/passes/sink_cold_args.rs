//! After unrolling, two cold calls can share a read-only data address.
//! The closest common dominator of the two uses can be inside the hot
//! loop. Move the address to one call and recreate it at the other.
use super::*;
use crate::passes::util::replace_use_in_inst;
use wz_ir::DataSection;

pub(super) fn sink(
    f: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    loops: &LoopForest,
) -> bool {
    let Some(m) = module else { return false };
    if cfg.level != OptLevel::Aggressive
        || cfg.target.target.arch != wz_target::Arch::AArch64
        || f.meta.cold
        || loops.loops.is_empty()
        || m.data_objects.is_empty()
    {
        return false;
    }

    let mut first = FxHashMap::default();
    let mut pairs = Vec::new();
    let mut counts = None;
    for (index, block) in f.blocks.iter().enumerate() {
        let bb = BlockId::from_usize(index);
        if !block.cold || block.region.is_valid() || !is_non_eh_block(f, bb) {
            continue;
        }
        for call in f.block_insts(bb) {
            let inst = &f.insts[call.index()];
            if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                continue;
            }
            for_each_inst_value_use(f, inst, |v| {
                let Some(meta) = f.value_meta(v) else { return };
                if meta.flags.contains(ValueFlags::IS_PARAM) {
                    return;
                }
                let id = InstId::new(meta.def);
                let def = f.insts[id.index()];
                if def.op != Opcode::AddrOfGlobal || def.flags != InstFlags::NONE {
                    return;
                }
                let from = f.inst_links[id.index()].block;
                if from.is_invalid() || f.blocks[from.index()].cold || loops.loop_depth(from) == 0 {
                    return;
                }
                // TLS address calculation may itself call into the runtime.
                let &[data] = f.inst_raw_operands(&def) else {
                    return;
                };
                if m.data_objects
                    .get(data as usize)
                    .is_none_or(|d| d.section != DataSection::Rodata)
                    || counts.get_or_insert_with(|| value_use_counts(f))[v.index()] != 2
                {
                    return;
                }
                if let Some(old) = first.insert(v, call)
                    && f.inst_links[old.index()].block != bb
                {
                    pairs.push((id, old, call));
                }
            });
        }
    }
    for &(def, old, call) in &pairs {
        let inst = f.insts[def.index()];
        let duplicate = clone_pure_inst_before(f, inst, call);
        let replaced = replace_use_in_inst(f, call, inst.result, duplicate);
        debug_assert!(replaced);
        move_inst_before(f, def, old);
    }
    !pairs.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, ModuleBuilder, Signature, TypeId, verify_module};
    use wz_target::TargetSpec;
    #[test]
    fn duplicates_only_read_only_addresses_exclusive_to_cold_calls() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (section, hot, second_cold) in [
            (DataSection::Rodata, false, true),
            (DataSection::Rodata, true, true),
            (DataSection::Rodata, false, false),
            (DataSection::Tls, false, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let obj = mb.add_data("descriptor", 8, section, vec![0; 8]);
            let err = mb.declare_extern(
                "report",
                Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            );
            let fid = mb.declare_function(
                "two_checks",
                vec![TypeId::I1, TypeId::I1],
                vec![],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(fid);
            let [pre, head, more, first, second, done, pad] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            b.jump(head);
            b.switch_to_block(head);
            let addr = b.addr_of_data(obj);
            if hot {
                b.call(err, &[addr], TypeId::VOID, None, None);
            }
            b.branch(b.param(0), more, first);
            b.switch_to_block(more);
            b.branch(b.param(1), head, second);
            b.switch_to_block(first);
            b.set_block_cold(first, true);
            b.invoke(err, &[addr], TypeId::VOID, done, pad, None, None);
            b.switch_to_block(second);
            b.set_block_cold(second, second_cold);
            b.call(err, &[addr], TypeId::VOID, None, None);
            b.jump(done);
            b.switch_to_block(done);
            b.ret(&[]);
            b.switch_to_block(pad);
            let (_, tok) = b.cleanup_pad(None, &[]);
            b.cleanup_ret(tok, None);
            b.finish();
            let mut module = mb.finish();
            verify_module(&module).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let snapshot = module.clone();
            SinkColdDefsPass
                .run(
                    module.defined_func_mut(fid).unwrap(),
                    Some(&snapshot),
                    &cfg,
                    &mut FunctionAnalysisCache::new(),
                )
                .unwrap();
            verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            let count = |bb| {
                f.block_insts(bb)
                    .filter(|i| f.insts[i.index()].op == Opcode::AddrOfGlobal)
                    .count()
            };
            let expect = section == DataSection::Rodata && !hot && second_cold;
            assert_eq!(
                [count(head), count(first), count(second)],
                if expect { [0, 1, 1] } else { [1, 0, 0] }
            );
        }
    }
}
