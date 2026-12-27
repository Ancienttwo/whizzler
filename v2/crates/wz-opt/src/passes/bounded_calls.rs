//! Exhaustive constant propagation for integer calls with a small input set.
//! No profiling or assumption about the inputs. If one evaluation fails, or
//! the module runs out of fuel, leave the whole call untouched.
use super::*;
use crate::passes::util::insert_const_int_before;
use wz_ir::ICmpPred;

const WORD: TypeId = TypeId::I64;
const MAX_CASES: usize = 8;
const MAX_VALUES: usize = 64;
const MAX_DEPTH: usize = 1024;
const MAX_ARGS: usize = 4;
type Args = [u64; MAX_ARGS];

fn operand(f: &Function, v: ValueId) -> Option<&Inst> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize)
}

fn cases(f: &Function, v: ValueId, fuel: u8) -> Option<Vec<u64>> {
    if fuel == 0 || f.value_type(v) != Some(WORD) {
        return None;
    }
    let i = operand(f, v)?;
    if i.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(i) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let k = |v| const_int_of(f, v).map(|p| p.0 as u64);
    let (other, c, reverse) = if let Some(n) = k(b) {
        (a, n, false)
    } else {
        (b, k(a)?, true)
    };
    match i.op {
        Opcode::SRem if !reverse && c >= 2 && c <= MAX_CASES as u64 / 2 => {
            let last = c as i64 - 1;
            Some((-last..=last).map(|x| x as u64).collect())
        }
        Opcode::URem if !reverse && (2..=MAX_CASES as u64).contains(&c) => Some((0..c).collect()),
        Opcode::And if c > 0 && c < MAX_CASES as u64 => {
            Some((0..=c).filter(|x| x & !c == 0).collect())
        }
        Opcode::Add
        | Opcode::Sub
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Mul
        | Opcode::Shl => {
            let mut set = cases(f, other, fuel - 1)?;
            for x in &mut set {
                let (l, r) = if reverse { (c, *x) } else { (*x, c) };
                *x = match i.op {
                    Opcode::Add => l.wrapping_add(r),
                    Opcode::Sub => l.wrapping_sub(r),
                    Opcode::And => l & r,
                    Opcode::Or => l | r,
                    Opcode::Xor => l ^ r,
                    Opcode::Mul => l.wrapping_mul(r),
                    Opcode::Shl if r < 64 => l << r,
                    _ => return None,
                };
            }
            set.sort_unstable();
            set.dedup();
            Some(set)
        }
        _ => None,
    }
}

pub(super) struct Fold {
    arg: ValueId,
    results: Vec<(u64, u64)>,
}

// Inlining can expose the same call many times with different SSA IDs.
// Cache by its full abstract input, scoped to the immutable module scan.
#[derive(PartialEq, Eq, Hash)]
struct Key {
    callee: FuncId,
    varying: usize,
    fixed: Args,
    domain: Vec<u64>,
}
pub(super) struct Budget {
    cache: FxHashMap<Key, Vec<(u64, u64)>>,
    steps: usize,
    attempts: usize,
}

impl Budget {
    pub(super) fn new() -> Self {
        Self {
            cache: FxHashMap::default(),
            steps: 8_000_000,
            attempts: 16,
        }
    }
    pub(super) fn try_call(
        &mut self,
        f: &Function,
        caller: &Function,
        call: &Inst,
        args: &[u32],
    ) -> Option<Fold> {
        if f.sig.returns != [WORD]
            || args.is_empty()
            || args.len() > MAX_ARGS
            || f.values.len() > MAX_VALUES
            || f.blocks.len() > 16
            || f.insts.len() > 128
            || f.sig.params.iter().any(|&t| t != WORD)
            || !matches!(call.op, Opcode::Call | Opcode::TailCall)
            || call.flags != InstFlags::NONE
            || !f
                .aux_calls
                .iter()
                .any(|cd| cd.target == CallTarget::Direct(f.id))
        {
            return None;
        }
        if (call.op == Opcode::TailCall && caller.sig.returns != [WORD])
            || (call.op == Opcode::Call && caller.value_type(call.result) != Some(WORD))
        {
            return None;
        }
        let cd = caller.aux_calls.get(call.aux as usize)?;
        if cd.funclet.is_some() || cd.fixed_arg_count.is_some() {
            return None;
        }
        let mut inputs = [0; MAX_ARGS];
        let mut variable = None;
        for (idx, &word) in args.iter().enumerate() {
            let v = ValueId::new(word);
            if let Some((c, 64)) = const_int_of(caller, v) {
                inputs[idx] = c as u64;
            } else if variable.is_none() {
                variable = Some((idx, v));
            } else {
                return None;
            }
        }
        let (idx, arg) = variable?;
        let domain = cases(caller, arg, 6)?;
        if domain.len() < 2 {
            return None;
        }
        let signature = Key {
            callee: f.id,
            varying: idx,
            fixed: inputs,
            domain,
        };
        if let Some(results) = self.cache.get(&signature) {
            return Some(Fold {
                arg,
                results: results.clone(),
            });
        }
        if self.steps == 0 || self.attempts == 0 {
            return None;
        }
        let program = Program::decode(f, f.params[idx])?;
        self.attempts -= 1;
        let mut results = Vec::with_capacity(signature.domain.len());
        let mut stack = Vec::new();
        let mut memo = FxHashMap::default();
        for &key in &signature.domain {
            inputs[idx] = key;
            let answer = program.eval(inputs, &mut stack, &mut memo, &mut self.steps)?;
            results.push((key, answer));
        }
        self.cache.insert(signature, results.clone());
        Some(Fold { arg, results })
    }
}

// A compact execution tape keeps the loop allocation-free. In particular,
// an interpreted call has no addressable frame, effects, traps or globals.
// Parallel phi reads are staged before copying any results into registers.
enum Op {
    Const(usize, u64),
    Binary(usize, Opcode, usize, usize),
    Unary(usize, Opcode, usize),
    Test(usize, bool, usize, usize),
    Recur(usize, [usize; MAX_ARGS]),
    Jump(usize),
    Branch(usize, usize, usize, bool),
    Return(usize),
}
struct Block {
    phis: Vec<(usize, Vec<(usize, usize)>)>,
    ops: Vec<Op>,
}
struct Program {
    blocks: Vec<Block>,
    params: Vec<usize>,
    memoize: bool,
}

impl Program {
    fn decode(f: &Function, dynamic: ValueId) -> Option<Self> {
        let mut blocks = Vec::new();
        let mut calls = 0;
        for (idx, b) in f.blocks.iter().enumerate() {
            if b.region.is_valid() {
                return None;
            }
            let mut phis = Vec::new();
            let mut ops = Vec::new();
            for id in f.block_insts(BlockId::from_usize(idx)) {
                let i = f.insts[id.index()];
                if i.flags != InstFlags::NONE {
                    return None;
                }
                let out = i.result.index();
                let words = f.inst_raw_operands(&i);
                if i.result.is_valid()
                    && f.value_type(i.result)
                        != Some(if i.op == Opcode::ICmp {
                            TypeId::I1
                        } else {
                            WORD
                        })
                {
                    return None;
                }
                let op = match (i.op, words) {
                    (Opcode::Phi, _) if phis.len() < 8 => {
                        phis.push((
                            out,
                            f.phi_incomings(&i)
                                .into_iter()
                                .map(|(p, v)| (p.index(), v.index()))
                                .collect(),
                        ));
                        continue;
                    }
                    (Opcode::ConstInt | Opcode::ConstZero, _) => {
                        Op::Const(out, const_int_of(f, i.result)?.0 as u64)
                    }
                    (Opcode::Neg | Opcode::Not, &[a]) => Op::Unary(out, i.op, a as usize),
                    (
                        Opcode::Add
                        | Opcode::Sub
                        | Opcode::Mul
                        | Opcode::Or
                        | Opcode::And
                        | Opcode::Xor
                        | Opcode::Shl
                        | Opcode::AShr
                        | Opcode::LShr,
                        &[a, b],
                    ) => Op::Binary(out, i.op, a as usize, b as usize),
                    (Opcode::ICmp, &[a, b]) => {
                        if f.value_type(ValueId::new(a)) != Some(WORD) {
                            return None;
                        }
                        let pred = ICmpPred::from_u16(i.aux)?;
                        if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                            return None;
                        }
                        Op::Test(out, pred == ICmpPred::Eq, a as usize, b as usize)
                    }
                    (Opcode::Call, _) => {
                        let cd = f.aux_calls.get(i.aux as usize)?;
                        if cd.target != CallTarget::Direct(f.id)
                            || cd.funclet.is_some()
                            || cd.fixed_arg_count.is_some()
                            || words.len() != f.params.len()
                        {
                            return None;
                        }
                        let mut a = [0; MAX_ARGS];
                        for (dst, &word) in a.iter_mut().zip(words) {
                            *dst = word as usize;
                        }
                        calls += 1;
                        Op::Recur(out, a)
                    }
                    (Opcode::Jump, &[b]) => Op::Jump(b as usize),
                    (Opcode::Branch, &[c, t, e]) => {
                        let cmp = operand(f, ValueId::new(c))?;
                        let consumes = cmp.op == Opcode::ICmp
                            && f.inst_raw_operands(cmp).contains(&dynamic.raw());
                        Op::Branch(c as usize, t as usize, e as usize, consumes)
                    }
                    (Opcode::Return, &[v]) => Op::Return(v as usize),
                    _ => return None,
                };
                ops.push(op);
            }
            blocks.push(Block { phis, ops });
        }
        if calls == 0 {
            return None;
        }
        Some(Self {
            blocks,
            params: f.params.iter().map(|v| v.index()).collect(),
            memoize: calls > 1,
        })
    }

    fn eval(
        &self,
        input: Args,
        stack: &mut Vec<Frame>,
        memo: &mut FxHashMap<Args, u64>,
        fuel: &mut usize,
    ) -> Option<u64> {
        stack.push(Frame::new(&self.params, input, 0));
        let mut consumed = false;
        let mut staged = [0; 8];
        loop {
            let depth = stack.len();
            let frame = stack.last_mut()?;
            let block = &self.blocks[frame.block];
            let r = &mut frame.vars;
            if frame.pc == 0 {
                *fuel = (*fuel).checked_sub(block.ops.len() + block.phis.len())?;
                for (temp, (_, incoming)) in staged.iter_mut().zip(&block.phis) {
                    *temp = r[incoming.iter().find(|p| p.0 == frame.prev)?.1];
                }
                for (&temp, (dst, _)) in staged.iter().zip(&block.phis) {
                    r[*dst] = temp;
                }
            }
            let op = block.ops.get(frame.pc)?;
            frame.pc += 1;
            match *op {
                Op::Const(out, c) => r[out] = c,
                Op::Unary(out, op, a) => {
                    r[out] = if op == Opcode::Neg {
                        r[a].wrapping_neg()
                    } else {
                        !r[a]
                    }
                }
                Op::Test(out, eq, a, b) => r[out] = u64::from((r[a] == r[b]) == eq),
                Op::Binary(out, op, a, b) => {
                    let (x, y) = (r[a], r[b]);
                    r[out] = match op {
                        Opcode::Add => x.wrapping_add(y),
                        Opcode::Sub => x.wrapping_sub(y),
                        Opcode::Mul => x.wrapping_mul(y),
                        Opcode::And => x & y,
                        Opcode::Or => x | y,
                        Opcode::Xor => x ^ y,
                        Opcode::Shl if y < 64 => x << y,
                        Opcode::LShr if y < 64 => x >> y,
                        Opcode::AShr if y < 64 => ((x as i64) >> y) as u64,
                        _ => return None,
                    }
                }
                Op::Jump(dst) => frame.jump(dst),
                Op::Branch(c, t, e, uses) => {
                    // A replacement comparison must not introduce a new
                    // dependence on a potentially poison argument.
                    consumed |= uses && depth == 1;
                    let target = if r[c] != 0 { t } else { e };
                    frame.jump(target);
                }
                Op::Recur(out, vars) => {
                    if depth >= MAX_DEPTH {
                        return None;
                    }
                    let args = vars.map(|v| r[v]);
                    if self.memoize
                        && let Some(&answer) = memo.get(&args)
                    {
                        r[out] = answer;
                    } else {
                        stack.push(Frame::new(&self.params, args, out));
                    }
                }
                Op::Return(v) => {
                    let answer = r[v];
                    let dest = frame.dest;
                    if self.memoize && memo.len() < 4096 {
                        memo.insert(frame.input, answer);
                    }
                    stack.pop();
                    if let Some(caller) = stack.last_mut() {
                        caller.vars[dest] = answer;
                    } else {
                        return consumed.then_some(answer);
                    }
                }
            }
        }
    }
}
struct Frame {
    input: Args,
    dest: usize,
    vars: [u64; MAX_VALUES],
    block: usize,
    prev: usize,
    pc: usize,
}
impl Frame {
    fn new(params: &[usize], input: Args, dest: usize) -> Self {
        let mut vars = [0; MAX_VALUES];
        for (&idx, value) in params.iter().zip(input) {
            vars[idx] = value;
        }
        Self {
            input,
            dest,
            vars,
            block: 0,
            prev: usize::MAX,
            pc: 0,
        }
    }
    fn jump(&mut self, dst: usize) {
        self.prev = self.block;
        self.block = dst;
        self.pc = 0;
    }
}

impl Fold {
    pub(super) fn apply(self, f: &mut Function, site: InstId) {
        let mut results = self.results.into_iter();
        let mut value = insert_const_int_before(f, site, WORD, results.next().unwrap().1 as u128);
        for (k, a) in results {
            let key = insert_const_int_before(f, site, WORD, k as u128);
            let item = insert_const_int_before(f, site, WORD, a as u128);
            let mut emit = |ty, op, aux, words: &[u32]| {
                let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
                let (ops_start, ops_len) = f.push_operands(words);
                f.insert_inst_before(
                    site,
                    Inst {
                        op,
                        result,
                        aux,
                        ops_start,
                        ops_len,
                        flags: InstFlags::NONE,
                    },
                );
                result
            };
            let c = emit(
                TypeId::I1,
                Opcode::ICmp,
                ICmpPred::Eq as u16,
                &[self.arg.raw(), key.raw()],
            );
            value = emit(WORD, Opcode::Select, 0, &[c.raw(), item.raw(), value.raw()]);
        }
        let i = f.insts[site.index()];
        if i.op == Opcode::TailCall {
            let (ops_start, ops_len) = f.push_operands(&[value.raw()]);
            f.insts[site.index()] = Inst {
                op: Opcode::Return,
                aux: 0,
                ops_start,
                ops_len,
                ..i
            };
        } else {
            replace_all_uses_with(f, i.result, value);
            f.unlink_inst(site);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::OptPipeline;
    use wz_ir::{InterpConfig, InterpValue, Interpreter, ModuleBuilder, TargetSpec, verify_module};

    #[test]
    fn evaluate_the_full_signed_domain_or_retain_the_call() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (bias, io, expected) in [(5, false, true), (0, false, false), (5, true, false)] {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function(
                "weighted_count",
                vec![WORD, WORD],
                vec![WORD],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(f);
            let [entry, end, body] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let n = b.param(0);
            let x = b.param(1);
            let zero = b.const_int(WORD, 0);
            let one = b.const_int(WORD, 1);
            let c = b.icmp(ICmpPred::Eq, n, zero);
            b.branch(c, end, body);
            b.switch_to_block(end);
            b.ret(&[x]);
            b.switch_to_block(body);
            if io {
                let slot = b.create_slot(8, 8);
                let addr = b.addr_of_slot(slot);
                b.store_with_flags(addr, n, 8, InstFlags::VOLATILE);
            }
            let next = b.sub(n, one);
            let step = b.mul(x, n);
            let val = b.call(f, &[next, step], WORD, None, None).unwrap();
            b.ret(&[val]);
            b.finish();
            let mut entries = vec![];
            for (name, tail) in [("normal", false), ("sibling", true)] {
                let id = mb.declare_function(name, vec![WORD], vec![WORD], CallingConv::Rust);
                entries.push(id);
                let mut b = mb.build_function(id);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let x = b.param(0);
                let a = b.const_int(WORD, 3);
                let shift = b.const_int(WORD, bias);
                let r = b.binop(Opcode::SRem, InstFlags::NONE, x, a);
                let n = b.add(shift, r);
                let initial = b.const_int(WORD, 2);
                if tail {
                    b.tail_call(f, &[n, initial], None);
                } else {
                    let v = b.call(f, &[n, initial], WORD, None, None).unwrap();
                    let v = b.add(v, x);
                    b.ret(&[v]);
                }
                b.finish();
            }
            let mut m = mb.finish();
            m.defined_func_mut(f).unwrap().meta.linkage = Linkage::Internal;
            verify_module(&m).unwrap();
            let original = m.clone();
            let mut p =
                OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            p.add_module_pass(ConstSpecializePass);
            p.run_module(&mut m, None).unwrap();
            verify_module(&m).unwrap();
            for id in entries {
                let func = m.defined_func(id).unwrap();
                assert_eq!(
                    func.block_insts(BlockId::new(0))
                        .any(|id| func.insts[id.index()].op == Opcode::Select),
                    expected
                );
                if expected {
                    for val in [i64::MIN, -2, -1, 0, 1, 2, i64::MAX] {
                        let run = |m: &Module| {
                            Interpreter::new(m, InterpConfig::default())
                                .run(id, &[InterpValue::i64(val)])
                                .unwrap()
                                .status
                        };
                        assert_eq!(run(&original), run(&m));
                    }
                }
            }
        }
    }
}
