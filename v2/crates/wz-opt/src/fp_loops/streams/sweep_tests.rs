use super::*;
use crate::analysis::DomTree;
use crate::fuzz::diff_check_module;
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::TargetSpec;

#[test]
fn swaps_only_disjoint_grids_with_complete_rows_and_copies() {
    const N: u128 = 6 * 32;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (steps, columns, enabled) in [
        (10, 24, true),
        (11, 26, true),
        (9, 25, false),
        (7, 24, false),
    ] {
        let mut m = ModuleBuilder::new(target);
        let fid = m.declare_function("two_fields", vec![I, I], vec![I], CallingConv::Rust);
        let mut b = m.build_function(fid);
        let [
            start,
            init,
            entry,
            outer,
            row,
            head,
            update,
            row_end,
            link,
            copy,
            latch,
            finish,
            hash,
            exit,
        ] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(start);
        let offset = b.param(0);
        let length = b.param(1);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let pitch = b.const_int(I, 5);
        let width = b.const_int(I, columns);
        let height = b.const_int(I, 6);
        let cells = b.const_int(I, N);
        let all = b.const_int(I, N * 4);
        let limit = b.const_int(I, steps);
        let factor = b.const_f64(0.125);
        let multiplier = b.const_int(I, 193);
        let slot = b.create_slot((N * 4 * 8) as u32, 8);
        let metadata = b.create_slot(8, 8);
        let meta = b.addr_of_slot(metadata);
        let a = b.addr_of_slot(slot);
        let n = b.const_int(I, N * 8);
        let n3 = b.const_int(I, N * 8 * 3);
        let c = b.ptr_offset(a, n);
        let out = b.ptr_offset(a, offset);
        let aux = b.ptr_offset(a, n3);
        b.store(meta, length, 8);
        b.jump(init);
        b.switch_to_block(init);
        let (ini, j) = b.phi(I, &[(start, zero)]);
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, j, three);
        let ptr = b.ptr_offset(a, bytes);
        let x = b.cast(Opcode::SIToFP, j, F);
        b.store(ptr, x, 8);
        let next = b.add(j, one);
        let cont = b.icmp(ICmpPred::Slt, next, all);
        b.branch(cont, init, entry);
        b.add_phi_incoming(ini, init, next);
        b.switch_to_block(entry);
        b.jump(outer);
        b.switch_to_block(outer);
        let (time, t) = b.phi(I, &[(entry, zero)]);
        let tick = b.add(t, one);
        b.jump(row);
        b.switch_to_block(row);
        let (iy, y) = b.phi(I, &[(outer, zero)]);
        let ny = b.add(y, one);
        let origin = b.binop(Opcode::Shl, InstFlags::NONE, y, pitch);
        b.jump(head);
        b.switch_to_block(head);
        let (ix, x) = b.phi(I, &[(row, zero)]);
        let nx = b.add(x, one);
        let idx = b.add(x, origin);
        let len = b.load(meta, I, 8);
        let ok = b.icmp(ICmpPred::Ult, idx, len);
        b.branch(ok, update, finish);
        b.switch_to_block(update);
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, idx, three);
        let [pa, pc, po, pd] = [a, c, out, aux].map(|ptr| b.ptr_offset(ptr, bytes));
        let v = b.load(pa, F, 8);
        let w = b.load(pc, F, 8);
        let u = b.binop(Opcode::FMul, InstFlags::NONE, w, factor);
        let result = b.binop(Opcode::FAdd, InstFlags::NONE, v, u);
        b.store(po, result, 8);
        let again = b.load(pa, F, 8);
        let result = b.binop(Opcode::FSub, InstFlags::NONE, w, again);
        b.store(pd, result, 8);
        let cont = b.icmp(ICmpPred::Slt, nx, width);
        b.branch(cont, head, row_end);
        b.add_phi_incoming(ix, update, nx);
        b.switch_to_block(row_end);
        let cont = b.icmp(ICmpPred::Slt, ny, height);
        b.branch(cont, row, link);
        b.add_phi_incoming(iy, row_end, ny);
        b.switch_to_block(link);
        b.jump(copy);
        b.switch_to_block(copy);
        let (is, s) = b.phi(I, &[(link, zero)]);
        let next = b.add(s, one);
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, s, three);
        for (src, dst) in [(out, a), (aux, c)] {
            let sp = b.ptr_offset(src, bytes);
            let dp = b.ptr_offset(dst, bytes);
            let v = b.load(sp, F, 8);
            b.store(dp, v, 8);
        }
        let cont = b.icmp(ICmpPred::Slt, next, cells);
        b.branch(cont, copy, latch);
        b.add_phi_incoming(is, copy, next);
        b.switch_to_block(latch);
        let more = b.icmp(ICmpPred::Slt, tick, limit);
        b.branch(more, outer, finish);
        b.add_phi_incoming(time, latch, tick);
        b.switch_to_block(finish);
        b.jump(hash);
        b.switch_to_block(hash);
        let (index, i) = b.phi(I, &[(finish, zero)]);
        let (acc, h) = b.phi(I, &[(finish, zero)]);
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
        let ptr = b.ptr_offset(a, bytes);
        let v = b.load(ptr, I, 8);
        let p = b.mul(h, multiplier);
        let value = b.add(p, v);
        let next = b.add(i, one);
        let cont = b.icmp(ICmpPred::Slt, next, all);
        b.branch(cont, hash, exit);
        b.add_phi_incoming(index, hash, next);
        b.add_phi_incoming(acc, hash, value);
        b.switch_to_block(exit);
        b.ret(&[value]);
        b.finish();
        let original = m.finish();
        verify_module(&original).unwrap();
        let mut after = original.clone();
        let f = after.defined_func_mut(fid).unwrap();
        let g = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &g);
        let loops = LoopForest::compute(f, &g, &dom);
        let lp = &loops.loops[loops.block_loop[head.index()].unwrap().index()];
        let plan = analyze_sweep(f, &g, &loops, lp);
        assert_eq!(plan.is_some(), enabled);
        let Some(p) = plan else {
            continue;
        };
        emit_sweep(f, p);
        f.recompute_cfg();
        verify_module(&after).unwrap();
        for (offset, len) in [
            (N * 16, N),
            (N * 16, 80),
            (N * 16, N - 1),
            (0, N),
            (8, N),
            (8 * N, N),
            (24 * N, N),
        ] {
            let args = [offset, len].map(|v| InterpValue::i64(v as i64));
            diff_check_module(&original, &after, fid, &args, InterpConfig::default()).unwrap();
        }
    }
}
