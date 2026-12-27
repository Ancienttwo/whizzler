//! When a descending search returns its stopping position, the common
//! successor can use the header index directly. After unrolling, each
//! early exit must instead supply the constant index for its iteration.
use super::*;

pub(super) struct Merge {
    pub(super) join: BlockId,
    early: BlockId,
    pub(super) users: Vec<InstId>,
}

impl Merge {
    pub(super) fn matching(
        f: &Function,
        cfg: &CfgInfo,
        hdr: BlockId,
        normal: BlockId,
        early: BlockId,
    ) -> Option<Self> {
        let destination = |bb: BlockId| {
            let b = &f.blocks[bb.index()];
            if b.first_inst != b.last_inst || b.last_inst.is_invalid() || b.region.is_valid() {
                return None;
            }
            let last = &f.insts[b.last_inst.index()];
            (last.op == Opcode::Jump).then(|| BlockId::new(f.inst_raw_operands(last)[0]))
        };
        let join = destination(early)?;
        if destination(normal)? != join || cfg.preds(normal) != [hdr] || cfg.preds(join).len() != 2
        {
            return None;
        }
        Some(Self {
            join,
            early,
            users: Vec::new(),
        })
    }

    pub(super) fn insert(&self, f: &mut Function, p: &SmallUnrollPlan) {
        if self.users.is_empty() {
            return;
        }
        let iv = p.hdr_phis[p.iv_idx].1;
        // clone_side_exit supplies the early values. rewrite_exit_uses
        // supplies the final index for the fallthrough after the last step.
        let first = f.blocks[self.join.index()].first_inst;
        let result = f.alloc_value(f.insts.len() as u32, p.iv_ty, ValueFlags::NONE);
        let (ops_start, ops_len) =
            f.push_operands(&[p.exit_bb.raw(), iv.raw(), self.early.raw(), iv.raw()]);
        f.insert_inst_before(
            first,
            Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
        for &id in &self.users {
            replace_use_in_inst(f, id, iv, result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::TargetSpec;
    #[test]
    fn countdown_carries_stopping_index_to_join_and_later_uses() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let ty = TypeId::I64;
        for (count, enabled) in [(2, true), (5, true), (8, true), (9, false)] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("last_match", vec![ty], vec![ty], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, hdr, body, latch, early, normal, join, tail] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let z = b.const_int(ty, 0);
            let one = b.const_int(ty, 1);
            let n = b.const_int(ty, count);
            b.jump(hdr);
            b.switch_to_block(hdr);
            let (phi, iv) = b.phi(ty, &[(pre, n)]);
            let more = b.icmp(ICmpPred::Sgt, iv, z);
            b.branch(more, body, normal);
            b.switch_to_block(body);
            let next = b.sub(iv, one);
            let found = b.icmp(ICmpPred::Eq, next, b.param(0));
            b.branch(found, early, latch);
            b.switch_to_block(latch);
            b.add_phi_incoming(phi, latch, next);
            b.jump(hdr);
            for bb in [early, normal] {
                b.switch_to_block(bb);
                b.jump(join);
            }
            b.switch_to_block(join);
            let (_, code) = b.phi(ty, &[(early, n), (normal, z)]);
            let sum = b.add(iv, code);
            b.jump(tail);
            b.switch_to_block(tail);
            let result = b.add(sum, iv);
            b.ret(&[result]);
            b.finish();
            let before = m.finish();
            for arg in -1..=count as i64 {
                let after = diff_check_pass(
                    &before,
                    &SmallConstLoopUnrollPass,
                    id,
                    &[InterpValue::i64(arg)],
                    OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(id).unwrap();
                let cfg = CfgInfo::compute(f);
                assert_eq!(cfg.preds(join).len() > 2, enabled);
            }
        }
    }
}
