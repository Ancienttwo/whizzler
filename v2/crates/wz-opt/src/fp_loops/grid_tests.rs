// Run the vector pass on signed and conditional stencils and observe all output
// words through an order-sensitive digest. Exercise disjoint, identical, and
// partially overlapping views of one allocation.
use super::*;

#[test]
fn rolling_columns_check_wraparound_aliases_and_incomplete_rows() {
    const W: u128 = 16;
    const N: u128 = W * W;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for conditional in [false, true] {
        for complete in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("mean", vec![I, I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let mem = b.create_slot((N * 2 * 8) as u32, 8);
            let [entry, init, pre, h, exit, read, done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let src = b.addr_of_slot(mem);
            let dst = b.ptr_offset(src, b.param(0));
            let seed = b.param(1);
            let [zero, one, two, three, log, mask, len, limit, w1, den, prime] = [
                0,
                1,
                2,
                3,
                W.ilog2() as u128,
                W - 1,
                N,
                N * 2,
                W + 1,
                7,
                1000003,
            ]
            .map(|n| b.const_int(I, n));
            let end = if complete { len } else { b.const_int(I, N - 1) };
            b.jump(init);
            b.switch_to_block(init);
            let (ci, c) = b.phi(I, &[(entry, zero)]);
            let off = b.binop(Opcode::Shl, STRICT, c, three);
            let p = b.ptr_offset(src, off);
            let m = b.mul(c, prime);
            let val = b.mul(m, seed);
            b.store(p, val, 8);
            let nc = b.add(c, one);
            b.add_phi_incoming(ci, init, nc);
            let more = b.icmp(ICmpPred::Ult, nc, limit);
            b.branch(more, init, pre);
            b.switch_to_block(pre);
            b.jump(h);
            b.switch_to_block(h);
            let (ii, i) = b.phi(I, &[(pre, zero)]);
            let next = b.add(i, one);
            let x = b.binop(Opcode::And, STRICT, i, mask);
            let y = b.binop(Opcode::LShr, STRICT, i, log);
            let rx = b.add(w1, x);
            let ry = b.add(w1, y);
            let mut sum = None;
            let xs = [zero, one, two].map(|v| {
                let a = if v == zero { rx } else { b.sub(rx, v) };
                b.binop(Opcode::And, STRICT, a, mask)
            });
            for dy in [zero, one, two] {
                let a = if dy == zero { ry } else { b.sub(ry, dy) };
                let sy = b.binop(Opcode::And, STRICT, a, mask);
                let row = b.binop(Opcode::Shl, STRICT, sy, log);
                for sx in xs {
                    if conditional && dy == one && sx == xs[1] {
                        continue;
                    }
                    let j = b.binop(Opcode::Or, STRICT, sx, row);
                    let off = b.binop(Opcode::Shl, STRICT, j, three);
                    let p = b.ptr_offset(src, off);
                    let v = b.load(p, I, 8);
                    sum = Some(sum.map_or(v, |acc| b.add(acc, v)));
                }
            }
            let (latch, q) = if conditional {
                let [alt, read_center, hit, miss, join] = std::array::from_fn(|_| b.create_block());
                let a = b.icmp(ICmpPred::Eq, sum.unwrap(), two);
                b.branch(a, hit, alt);
                b.switch_to_block(alt);
                let c = b.icmp(ICmpPred::Eq, sum.unwrap(), three);
                b.branch(c, read_center, miss);
                b.switch_to_block(read_center);
                let off = b.binop(Opcode::Shl, STRICT, i, three);
                let ptr = b.ptr_offset(src, off);
                let center = b.load(ptr, I, 8);
                let is = b.icmp(ICmpPred::Eq, center, zero);
                b.branch(is, hit, miss);
                b.switch_to_block(hit);
                b.jump(join);
                b.switch_to_block(miss);
                b.jump(join);
                b.switch_to_block(join);
                let (_, out) = b.phi(I, &[(hit, prime), (miss, one)]);
                (join, out)
            } else {
                (h, b.sdiv(sum.unwrap(), den))
            };
            let off = b.binop(Opcode::Shl, STRICT, i, three);
            let p = b.ptr_offset(dst, off);
            b.store(p, q, 8);
            b.add_phi_incoming(ii, latch, next);
            let more = b.icmp(ICmpPred::Slt, next, end);
            b.branch(more, h, exit);
            b.switch_to_block(exit);
            b.jump(read);
            b.switch_to_block(read);
            let (ji, j) = b.phi(I, &[(exit, zero)]);
            let (di, d) = b.phi(I, &[(exit, seed)]);
            let off = b.binop(Opcode::Shl, STRICT, j, three);
            let p = b.ptr_offset(dst, off);
            let v = b.load(p, I, 8);
            let acc = b.mul(d, prime);
            let digest = b.add(acc, v);
            let nj = b.add(j, one);
            b.add_phi_incoming(ji, read, nj);
            b.add_phi_incoming(di, read, digest);
            let more = b.icmp(ICmpPred::Ult, nj, len);
            b.branch(more, read, done);
            b.switch_to_block(done);
            b.ret(&[digest]);
            b.finish();
            let m = mb.finish();
            verify_module(&m).unwrap();
            for (offset, seed) in [
                (N as i64 * 8, -1),
                (N as i64 * 8, i64::MAX / 13),
                (0, 31),
                (8, -5),
                ((N as i64 - 1) * 8, 29),
            ] {
                let after = diff_check_pipeline(
                    &m,
                    &pipeline(target),
                    id,
                    &[InterpValue::i64(offset), InterpValue::i64(seed)],
                    InterpConfig::default(),
                )
                .unwrap();
                assert_eq!(
                    contains(
                        after.defined_func(id).unwrap(),
                        Opcode::VecShuffle,
                        TypeId::V128_I64
                    ),
                    complete
                );
            }
        }
    }
}
