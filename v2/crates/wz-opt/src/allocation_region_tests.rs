use super::*;
use std::cell::RefCell;
use wz_ir::{
    ExternAction, FunctionMeta, InterpConfig, InterpError, InterpStatus, InterpValue as V,
    Interpreter, Pointer, ShadowMemory, Signature, verify_module,
};
use wz_target::TargetSpec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    Normal,
    ReturnAddress,
    LeakRoot,
    Volatile,
    StoreOnDrop,
    RecurseOnSelf,
    BadStep,
    Alias,
    Piggyback,
    RecoverNull,
    CustomAllocator,
}

fn fixture(fanout: usize, variant: Variant) -> (Module, FuncId) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let mut meta = FunctionMeta::new(target.features);
    meta.linkage = Linkage::Internal;
    meta.opt_level = OptLevel::Aggressive;
    let sig = |params, returns| Signature::new(params, returns, CallingConv::Rust);
    let allocator = if variant == Variant::CustomAllocator {
        "custom"
    } else {
        "__rust_alloc"
    };
    let alloc = m.declare_extern_func(allocator, sig(vec![INT, INT], vec![PTR]));
    let free = m.declare_extern_func("__rust_dealloc", sig(vec![PTR, INT, INT], vec![]));
    let pers = m.declare_extern_func(
        "personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let build = m.define_function("make", sig(vec![INT], vec![PTR, PTR]), Some(meta.clone()));
    let pair = m.func_signature(build).unwrap().call_result_type().unwrap();
    let read = m.define_function("digest", sig(vec![PTR], vec![INT]), Some(meta.clone()));
    let drop = m.define_function("release", sig(vec![PTR], vec![]), Some(meta.clone()));
    meta.personality = Some(pers);
    let caller = m.define_function("consume", sig(vec![INT], vec![INT]), Some(meta));
    {
        let mut b = FunctionBuilder::new(m.defined_func_mut(build).unwrap());
        let start = b.create_block();
        let leaf = b.create_block();
        let inner = b.create_block();
        b.switch_to_block(start);
        let depth = b.param(0);
        let zero = b.const_int(INT, 0);
        let one = b.const_int(INT, if variant == Variant::BadStep { 2 } else { 1 });
        let null = b.const_zero(PTR);
        let size = b.const_int(INT, 16);
        let align = b.const_int(INT, 8);
        let stop = b.icmp(ICmpPred::Eq, depth, zero);
        b.branch(stop, leaf, inner);
        for block in [leaf, inner] {
            b.switch_to_block(block);
            let mut fields = [[null; 2]; 2];
            if block == inner {
                let next = b.sub(depth, one);
                for record in fields.iter_mut().take(fanout) {
                    let child = b.call(build, &[next], pair, None, None).unwrap();
                    // Reverse lanes so that the first and second records do
                    // different work even for the single-recursion variant.
                    *record = [b.extract_result(child, 1), b.extract_result(child, 0)];
                }
            }
            let mut ptrs = Vec::new();
            for [x, y] in fields.into_iter().rev() {
                let ptr = b.call(alloc, &[size, align], PTR, None, None).unwrap();
                if variant == Variant::RecoverNull {
                    let missing = b.icmp(ICmpPred::Eq, ptr, null);
                    let fail = b.create_block();
                    let success = b.create_block();
                    b.branch(missing, fail, success);
                    b.switch_to_block(fail);
                    b.ret(&[null, null]);
                    b.switch_to_block(success);
                }
                b.store(ptr, x, 8);
                let tail = b.ptr_offset(ptr, align);
                b.store(tail, y, 8);
                ptrs.push(ptr);
            }
            b.ret(&[ptrs[1], ptrs[0]]);
        }
        b.finish();
    }
    for id in [read, drop] {
        let mut b = FunctionBuilder::new(m.defined_func_mut(id).unwrap());
        let start = b.create_block();
        let empty = b.create_block();
        let recurse = b.create_block();
        b.switch_to_block(start);
        let p = b.param(0);
        let align = b.const_int(INT, 8);
        let null = b.const_zero(PTR);
        let first = if id == read && variant == Variant::Volatile {
            b.load_with_flags(p, PTR, 8, InstFlags::VOLATILE)
        } else {
            b.load(p, PTR, 8)
        };
        let stop = b.icmp(ICmpPred::Eq, first, null);
        b.branch(stop, empty, recurse);
        b.switch_to_block(empty);
        if id == read {
            let v = b.const_int(INT, 1);
            b.ret(&[v]);
        } else {
            b.ret(&[]);
        }
        b.switch_to_block(recurse);
        let tail = b.ptr_offset(p, align);
        let last = b.load(tail, PTR, 8);
        if id == read {
            let a = b.call(read, &[first], INT, None, None).unwrap();
            let c = b.call(read, &[last], INT, None, None).unwrap();
            let three = b.const_int(INT, 3);
            let a = b.mul(three, a);
            let digest = b.add(a, c);
            let value = if variant == Variant::ReturnAddress {
                b.cast(Opcode::PtrToInt, first, INT)
            } else {
                digest
            };
            b.ret(&[value]);
        } else {
            if variant == Variant::StoreOnDrop {
                b.store(p, null, 8);
            }
            let size = b.const_int(INT, 16);
            for field in [first, last] {
                let arg = if variant == Variant::RecurseOnSelf {
                    p
                } else {
                    field
                };
                b.call(drop, &[arg], TypeId::VOID, None, None);
                b.call(free, &[field, size, align], TypeId::VOID, None, None);
            }
            b.ret(&[]);
        }
        b.finish();
    }
    {
        let mut b = FunctionBuilder::new(m.defined_func_mut(caller).unwrap());
        let entry = b.create_block();
        let body = b.create_block();
        let cont = b.create_block();
        let unwind = b.create_block();
        b.switch_to_block(entry);
        let slot = b.create_slot(16, 8);
        let root = b.addr_of_slot(slot);
        let eight = b.const_int(INT, 8);
        let n = b.param(0);
        let (_, res) = b.invoke(build, &[n], pair, body, unwind, None, None);
        b.switch_to_block(body);
        let a = b.extract_result(res.unwrap(), 0);
        let c = b.extract_result(res.unwrap(), 1);
        b.store(root, a, 8);
        let second = b.ptr_offset(root, eight);
        b.store(second, c, 8);
        let result = b.call(read, &[root], INT, None, None).unwrap();
        if variant == Variant::Piggyback {
            b.call(read, &[a], INT, None, None);
        }
        b.invoke(drop, &[root], TypeId::VOID, cont, unwind, None, None);
        b.switch_to_block(cont);
        let result = match variant {
            Variant::LeakRoot => b.cast(Opcode::PtrToInt, root, INT),
            Variant::Alias => {
                let addr = b.addr_of_slot(slot);
                b.cast(Opcode::PtrToInt, addr, INT)
            }
            _ => result,
        };
        b.ret(&[result]);
        b.switch_to_block(unwind);
        let (_, lp) = b.landingpad(PTR, pers, true, vec![]);
        b.resume(lp);
        b.finish();
    }
    verify_module(&m).unwrap();
    (m, caller)
}

fn optimize(m: &mut Module, level: OptLevel) -> bool {
    let cfg = OptPipelineConfig::for_level(level, m.target);
    let preserved = AllocationRegion
        .run(m, &cfg, &mut AnalysisCache::new(), None)
        .unwrap();
    verify_module(m).unwrap();
    preserved != PreservedAnalyses::ALL
}

#[derive(Default)]
struct Heap {
    live: Vec<(Pointer, V)>,
    sizes: Vec<usize>,
    fail: bool,
}

thread_local! {static HEAP:RefCell<Heap> = RefCell::default();}

fn allocate(mem: &mut ShadowMemory, args: &[V]) -> Result<ExternAction, InterpError> {
    let V::Int { bits, .. } = args[0] else {
        panic!()
    };
    assert_eq!(args[1], V::i64(8));
    let addr = HEAP.with_borrow_mut(|h| {
        h.sizes.push(bits as usize);
        if h.fail && bits > 16 {
            return Pointer::NULL;
        }
        let ptr = mem.alloc_external(&vec![0xa5; bits as usize], 8, true);
        h.live.push((ptr, args[0].clone()));
        ptr
    });
    Ok(ExternAction::Return(vec![V::Ptr(addr)]))
}

fn release(_: &mut ShadowMemory, args: &[V]) -> Result<ExternAction, InterpError> {
    let V::Ptr(addr) = args[0] else { panic!() };
    assert_eq!(args[2], V::i64(8));
    HEAP.with_borrow_mut(|h| {
        let index = h
            .live
            .iter()
            .position(|&(p, _)| p == addr)
            .expect("free of unknown/interior pointer");
        let (_, size) = h.live.swap_remove(index);
        assert_eq!(args[1], size);
    });
    Ok(ExternAction::Return(vec![]))
}

fn execute(m: &Module, caller: FuncId, n: i64, fail: bool) -> (InterpStatus, Vec<usize>) {
    HEAP.set(Heap {
        fail,
        ..Default::default()
    });
    let mut vm = Interpreter::new(m, InterpConfig::default());
    vm.register_extern("__rust_alloc", allocate);
    vm.register_extern("__rust_dealloc", release);
    let status = vm.run(caller, &[V::i64(n)]).unwrap().status;
    let heap = HEAP.take();
    assert!(heap.live.is_empty());
    assert!(matches!(status, InterpStatus::Returned(_)));
    (status, heap.sizes)
}

#[test]
fn batches_private_recursive_allocations_and_recovers_on_failure() {
    for fanout in [1, 2] {
        let (mut m, id) = fixture(fanout, Variant::Normal);
        let reference = m.clone();
        assert!(!optimize(&mut m, OptLevel::Default));
        assert!(optimize(&mut m, OptLevel::Aggressive));
        assert!(!optimize(&mut m, OptLevel::Aggressive));
        for n in 0..=6 {
            let (expected, sizes) = execute(&reference, id, n, false);
            let (out, batch) = execute(&m, id, n, false);
            assert_eq!(out, expected);
            assert_eq!(batch, [sizes.iter().sum::<usize>()]);
            let (fallback, requests) = execute(&m, id, n, true);
            assert_eq!(fallback, expected);
            assert_eq!(&requests[1..], &sizes);
        }
    }
}

#[test]
fn rejects_escape_observable_effects_and_unbounded_recursion() {
    for v in [
        Variant::ReturnAddress,
        Variant::LeakRoot,
        Variant::Volatile,
        Variant::StoreOnDrop,
        Variant::RecurseOnSelf,
        Variant::BadStep,
        Variant::Alias,
        Variant::Piggyback,
        Variant::RecoverNull,
        Variant::CustomAllocator,
    ] {
        let (mut m, _) = fixture(2, v);
        assert!(!optimize(&mut m, OptLevel::Aggressive), "{v:?}");
    }
}

#[test]
fn size_guard_precedes_dynamic_shift_and_allocation() {
    let (mut m, id) = fixture(2, Variant::Normal);
    let limit = recipe(
        &m,
        m.defined_func(m.find_func_by_name("make").unwrap())
            .unwrap(),
    )
    .unwrap()
    .max_depth();
    assert!((2u64.pow(limit + 1) - 1) * u64::from(STEP) <= u64::from(MAX_BYTES));
    assert!((2u64.pow(limit + 2) - 1) * u64::from(STEP) > u64::from(MAX_BYTES));
    assert!(optimize(&mut m, OptLevel::Aggressive));
    // Observe just the first few original calls. Oversized and wrapped shifts
    // must never produce a speculative allocation, even when it would fail.
    for n in [i64::from(limit) + 1, 64, -1] {
        HEAP.set(Heap {
            fail: true,
            ..Default::default()
        });
        let mut vm = Interpreter::new(
            &m,
            InterpConfig {
                step_fuel: 1000,
                max_call_depth: 128,
            },
        );
        vm.register_extern("__rust_alloc", allocate);
        let outcome = vm.run(id, &[V::i64(n)]);
        assert!(matches!(
            outcome,
            Err(InterpError::OutOfFuel | InterpError::StackOverflow)
        ));
        let sizes = HEAP.take().sizes;
        assert!(sizes.iter().all(|&s| s == RECORD as usize));
        if n == i64::from(limit) + 1 {
            assert!(!sizes.is_empty());
        }
    }
}
