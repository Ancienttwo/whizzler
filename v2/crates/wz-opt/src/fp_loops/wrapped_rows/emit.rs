//! Slide a pair of column sums through each wrapped row. A lane always
//! reads two contiguous i64 cells at an even column. Wrapping the next
//! pair at the *row* boundary also handles the final pair without padding.
use crate::passes::util::{rename_phi_pred, replace_terminator_target};
use wz_ir::{BlockId, Function, FunctionBuilder, ICmpPred, InstFlags, Opcode, TypeId, ValueId};

const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_I64;
const ELEM_BYTES: u64 = 8;
const ELEM_ALIGN: u32 = 8;
const MIN_WIDTH: u64 = 16;
const MAX_WIDTH: u64 = 16_384;

const SLIDE_MASK: [u8; 2] = [1, 2];

pub(super) struct Plan {
    pub(super) pre: BlockId,
    pub(super) header: BlockId,
    pub(super) exit: BlockId,
    pub(super) src: ValueId,
    pub(super) dst: ValueId,
    pub(super) width: u64,
    pub(super) dy: Vec<i64>,
    pub(super) op: Output,
}

pub(super) enum Output {
    Scale(i64),
    Threshold([u64; 5]),
}

// dy is a small set of distinct relative row indices, including the
// middle row when the output tests its original value.
fn sums(
    b: &mut FunctionBuilder<'_>,
    rows: &[ValueId],
    off: ValueId,
    center: Option<usize>,
) -> (ValueId, Option<ValueId>) {
    let mut middle = None;
    let sum = rows
        .iter()
        .enumerate()
        .map(|(i, &row)| {
            let p = b.ptr_offset(row, off);
            let v = b.load(p, V, ELEM_ALIGN);
            if Some(i) == center {
                middle = Some(v);
            }
            v
        })
        .collect::<Vec<_>>();
    (sum.into_iter().reduce(|a, c| b.add(a, c)).unwrap(), middle)
}

pub(super) fn emit(f: &mut Function, plan: &Plan) -> bool {
    if !plan.width.is_power_of_two()
        || !(MIN_WIDTH..=MAX_WIDTH).contains(&plan.width)
        || matches!(plan.op, Output::Scale(d) if d <= 0)
        || plan.dy.is_empty()
    {
        return false;
    }
    if plan.pre.index() >= f.blocks.len()
        || plan.header.index() >= f.blocks.len()
        || plan.exit.index() >= f.blocks.len()
        || plan.header == plan.pre
        || plan.header == plan.exit
        || plan.pre == plan.exit
        || f.value_type(plan.src) != Some(TypeId::PTR)
        || f.value_type(plan.dst) != Some(TypeId::PTR)
    {
        return false;
    }
    let pre_last = f.blocks[plan.pre.index()].last_inst;
    if !pre_last.is_valid() {
        return false;
    }
    let pre_term = f.insts[pre_last.index()];
    if pre_term.op != Opcode::Jump || f.inst_raw_operands(&pre_term) != [plan.header.raw()] {
        return false;
    }
    let exit_first = f.blocks[plan.exit.index()].first_inst;
    if exit_first.is_valid() && f.insts[exit_first.index()].op == Opcode::Phi {
        return false;
    }

    let width = plan.width;
    let row_bytes = width * ELEM_BYTES;
    let grid_bytes = row_bytes * width;
    let row_shift = u64::from(row_bytes.trailing_zeros());
    let center = if matches!(plan.op, Output::Threshold(_)) {
        let Some(c) = plan.dy.iter().position(|&y| y == 0) else {
            return false;
        };
        Some(c)
    } else {
        None
    };

    let check = f.create_block();
    let fast_pre = f.create_block();
    let row_head = f.create_block();
    let col_loop = f.create_block();
    let row_latch = f.create_block();

    replace_terminator_target(f, plan.pre, plan.header, check);
    rename_phi_pred(f, plan.header, plan.pre, check);

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(check);
    let len = b.const_int(I, grid_bytes.into());
    let disjoint =
        crate::passes::util::aarch64_ranges_disjoint(&mut b, plan.src, plan.dst, len, len);
    b.branch(disjoint, fast_pre, plan.header);
    b.set_branch_weight(check, 2000, 1);

    // 2. Fast-path loop preheader: materialize loop-invariant constants.
    b.switch_to_block(fast_pre);
    let zero = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let eight = b.const_int(I, 8);
    let sixteen = b.const_int(I, 16);
    let width_val = b.const_int(I, u128::from(width));
    let row_shift_val = b.const_int(I, u128::from(row_shift));
    let row_bytes_val = b.const_int(I, u128::from(row_bytes));
    let row_mask_bytes_val = b.const_int(I, u128::from(row_bytes - 1));
    let last_pair_off_val = b.const_int(I, u128::from(row_bytes - 16));
    let row_mask_val = b.const_int(I, u128::from(width - 1));
    let shifts = plan
        .dy
        .iter()
        .map(|&y| b.const_int(I, (y as u64).into()))
        .collect::<Vec<_>>();
    let mut constants = Vec::new();
    let divisor = match plan.op {
        Output::Scale(d) => Some(b.const_int(I, d as u128)),
        Output::Threshold(values) => {
            for value in values {
                let v = b.const_int(I, value.into());
                constants.push(b.vec_splat(v, V));
            }
            None
        }
    };
    b.jump(row_head);

    b.switch_to_block(row_head);
    let (y_phi, y) = b.phi(I, &[(fast_pre, zero)]);
    let (row_dst_phi, row_dst) = b.phi(TypeId::PTR, &[(fast_pre, plan.dst)]);
    let row_ptrs = shifts
        .into_iter()
        .map(|delta| {
            let shifted = b.add(y, delta);
            let row_idx = b.binop(Opcode::And, InstFlags::NONE, shifted, row_mask_val);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, row_idx, row_shift_val);
            b.ptr_offset(plan.src, off)
        })
        .collect::<Vec<_>>();
    let (prev_init, _) = sums(&mut b, &row_ptrs, last_pair_off_val, None);
    let (curr_init, center_init) = sums(&mut b, &row_ptrs, zero, center);
    b.jump(col_loop);

    // 4. Inner column-pair loop: slide 2-lane vertical sums with VecShuffle [1, 2].
    b.switch_to_block(col_loop);
    let (col_phi, col_bytes) = b.phi(I, &[(row_head, zero)]);
    let (prev_phi, prev) = b.phi(V, &[(row_head, prev_init)]);
    let (curr_phi, curr) = b.phi(V, &[(row_head, curr_init)]);
    let (dst_phi, cur_dst) = b.phi(TypeId::PTR, &[(row_head, row_dst)]);

    let mid = center_init.map(|v| b.phi(V, &[(row_head, v)]));
    let next_col_bytes = b.add(col_bytes, sixteen);
    let wrap_col_bytes = b.binop(
        Opcode::And,
        InstFlags::NONE,
        next_col_bytes,
        row_mask_bytes_val,
    );
    let (next, next_mid) = sums(&mut b, &row_ptrs, wrap_col_bytes, center);
    // [prev.1, curr.0] and [curr.1, next.0] are the two horizontal
    // neighbours. All adds are wrapping, so column-first is exact.
    let left = b.vec_shuffle(prev, curr, &SLIDE_MASK);
    let sum_lc = b.add(left, curr);
    let right = b.vec_shuffle(curr, next, &SLIDE_MASK);
    let sum_all = b.add(sum_lc, right);

    if let Some(div) = divisor {
        let sum0 = b.vec_extract_lane(sum_all, 0);
        let sum1 = b.vec_extract_lane(sum_all, 1);
        let q0 = b.sdiv(sum0, div);
        let q1 = b.sdiv(sum1, div);
        b.store(cur_dst, q0, ELEM_ALIGN);
        let hi = b.ptr_offset(cur_dst, eight);
        b.store(hi, q1, ELEM_ALIGN);
    } else {
        let (phi, cell) = mid.unwrap();
        b.add_phi_incoming(phi, col_loop, next_mid.unwrap());
        // The source did not include this cell in its reduction. Since
        // addition is modular, removing it here also handles overflow.
        let neighbors = b.sub(sum_all, cell);
        let a = b.icmp(ICmpPred::Eq, neighbors, constants[0]);
        let c = b.icmp(ICmpPred::Eq, neighbors, constants[1]);
        let test = b.icmp(ICmpPred::Eq, cell, constants[2]);
        let and = b.binop(Opcode::And, InstFlags::NONE, c, test);
        let mask = b.binop(Opcode::Or, InstFlags::NONE, a, and);
        let out = b.vec_select(mask, constants[3], constants[4], false);
        b.store(cur_dst, out, ELEM_ALIGN);
    }
    let next_dst = b.ptr_offset(cur_dst, sixteen);

    let col_more = b.icmp(ICmpPred::Ne, next_col_bytes, row_bytes_val);
    b.branch(col_more, col_loop, row_latch);
    b.set_branch_weight(col_loop, (width / 2 - 1) as u32, 1);

    b.add_phi_incoming(col_phi, col_loop, next_col_bytes);
    b.add_phi_incoming(prev_phi, col_loop, curr);
    b.add_phi_incoming(curr_phi, col_loop, next);
    b.add_phi_incoming(dst_phi, col_loop, next_dst);

    // 5. Outer row latch: advance row index and exit after `width` rows.
    b.switch_to_block(row_latch);
    let next_y = b.add(y, one);
    let row_more = b.icmp(ICmpPred::Ne, next_y, width_val);
    b.branch(row_more, row_head, plan.exit);
    b.set_branch_weight(row_latch, (width - 1) as u32, 1);

    b.add_phi_incoming(y_phi, row_latch, next_y);
    b.add_phi_incoming(row_dst_phi, row_latch, next_dst);

    true
}
