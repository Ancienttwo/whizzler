use wz_ir::{
    CallingConv, InstFlags, InterpConfig, ModuleBuilder, Opcode, TargetSpec, TypeId,
    ValueFlags, ValueRange,
};
use wz_target::OptLevel;

use super::*;
use crate::fuzz::diff_check_pass;
use crate::pipeline::OptPipelineConfig;

#[test]
fn dse_eliminates_overwritten_and_unread_noescape_stores_and_adce_sweeps_pure() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function(
        "dse_adce",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let out_ptr = fb.param(0);
        let x = fb.param(1);
        fb.add_value_flags(out_ptr, ValueFlags::NO_ALIAS);

        let dead_slot = fb.create_slot(8, 8);
        let live_slot = fb.create_slot(8, 8);

        fb.switch_to_block(bb0);
        let p_dead = fb.addr_of_slot(dead_slot);
        let p_live = fb.addr_of_slot(live_slot);

        // Dead pure computation with ValueRange metadata (must be swept & range scrubbed).
        let c99 = fb.const_int(TypeId::I64, 99);
        let dead_arith = fb.add(x, c99);
        fb.set_value_range(dead_arith, ValueRange::new(0, 1000));

        // Store to unread NoEscape slot -> eliminated by DSE, then dead_arith swept by ADCE!
        fb.store(p_dead, dead_arith, 8);

        // Overwritten store on live_slot with no intervening aliasing load -> first store dead!
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.store(p_live, c1, 8);
        // Intervening load from NoAlias param does NOT alias live_slot.
        let loaded_param = fb.load(out_ptr, TypeId::I64, 8);
        fb.store(p_live, c2, 8);
        let from_live = fb.load(p_live, TypeId::I64, 8);

        // Overwritten store to param pointer (same base, same offset, no intervening load).
        fb.store(out_ptr, c1, 8);
        let final_val = fb.add(loaded_param, from_live);
        fb.store(out_ptr, final_val, 8);

        fb.ret(&[final_val]);
        fb.finish();
    }

    let g = mb.add_data(
        "buf",
        8,
        wz_ir::DataSection::Data,
        10u64.to_le_bytes().to_vec(),
    );
    let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let gp = fb.addr_of_data(g);
        let c5 = fb.const_int(TypeId::I64, 5);
        let res = fb.call(fid, &[gp, c5], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &DseAdcePass,
        entry,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("diff_check_pass must pass");

    let f = after.defined_func(fid).unwrap();
    let store_count = f
        .block_insts(BlockId::new(0))
        .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
        .count();
    assert_eq!(
        store_count, 2,
        "expected only 2 live stores remaining (live_slot final + out_ptr final)"
    );
    assert!(
        f.value_ranges.is_empty(),
        "ADCE must scrub value_ranges for unlinked pure values"
    );
}

#[test]
fn dse_preserves_volatile_and_intervening_aliasing_load() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function("keep_stores", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let slot = fb.create_slot(8, 8);
        let vslot = fb.create_slot(8, 8);

        fb.switch_to_block(bb0);
        let p = fb.addr_of_slot(slot);
        let vp = fb.addr_of_slot(vslot);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);

        // Volatile stores to an unread slot must NEVER be eliminated.
        fb.store_with_flags(vp, c1, 8, InstFlags::VOLATILE);
        fb.store_with_flags(vp, c2, 8, InstFlags::VOLATILE);

        // Intervening load between two stores to the same slot keeps the first store live.
        fb.store(p, c1, 8);
        let mid = fb.load(p, TypeId::I64, 8);
        fb.store(p, c2, 8);
        let last = fb.load(p, TypeId::I64, 8);
        let sum = fb.add(mid, last);
        fb.ret(&[sum]);
        fb.finish();
    }
    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &DseAdcePass,
        fid,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("diff_check_pass must pass");

    let f = after.defined_func(fid).unwrap();
    let store_count = f
        .block_insts(BlockId::new(0))
        .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
        .count();
    assert_eq!(store_count, 4, "all 4 stores (2 volatile + 2 observed) must survive");
}

#[test]
fn dse_forwards_noescape_memset_chain_and_eliminates_temp_slots() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function(
        "init_chain",
        vec![TypeId::PTR],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let out_ptr = fb.param(0);
        let s0 = fb.create_slot(64, 8);
        let s1 = fb.create_slot(64, 8);

        fb.switch_to_block(bb0);
        let p0 = fb.addr_of_slot(s0);
        let p1 = fb.addr_of_slot(s1);
        let zero = fb.const_int(TypeId::I8, 0x5a);
        let len = fb.const_int(TypeId::I64, 64);
        fb.memset(p0, zero, len, 8, false);
        fb.memcpy(p1, p0, len, 8, false);
        fb.memcpy(out_ptr, p1, len, 8, false);
        fb.ret(&[]);
        fb.finish();
    }
    let g = mb.add_data("buf", 8, wz_ir::DataSection::Data, vec![0u8; 64]);
    let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let gp = fb.addr_of_data(g);
        let _ = fb.call(fid, &[gp], TypeId::VOID, None, None);
        let loaded = fb.load(gp, TypeId::I64, 8);
        fb.ret(&[loaded]);
        fb.finish();
    }

    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &DseAdcePass,
        entry,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("diff_check_pass must pass");

    let f = after.defined_func(fid).unwrap();
    let mem_ops: Vec<Opcode> = f
        .block_insts(BlockId::new(0))
        .map(|iid| f.insts[iid.index()].op)
        .filter(|op| matches!(op, Opcode::Memset | Opcode::Memcpy | Opcode::Memmove))
        .collect();
    assert_eq!(
        mem_ops,
        vec![Opcode::Memset],
        "chained slot memset->memcpy->memcpy must collapse to a single Memset on out_ptr"
    );
}

#[test]
fn dse_preserves_store_read_by_memcpy() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function("memcpy_read", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let src = fb.create_slot(8, 8);
        let dst = fb.create_slot(8, 8);

        fb.switch_to_block(bb0);
        let p_src = fb.addr_of_slot(src);
        let p_dst = fb.addr_of_slot(dst);
        let c77 = fb.const_int(TypeId::I64, 77);
        let len = fb.const_int(TypeId::I64, 8);
        fb.store(p_src, c77, 8);
        fb.memcpy(p_dst, p_src, len, 8, false);
        let out = fb.load(p_dst, TypeId::I64, 8);
        fb.ret(&[out]);
        fb.finish();
    }
    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    diff_check_pass(
        &module,
        &DseAdcePass,
        fid,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("store feeding memcpy must NOT be eliminated");
}

#[test]
fn dse_kills_dead_memset_and_preserves_volatile_and_self_memmove() {
    // 1) Dead Memset(32) overwritten by disjoint Memcpy(32) is eliminated;
    //    dead Store(dst) overwritten by Memset(32) is eliminated too.
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function(
        "memset_overwritten_by_memcpy",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let src_ptr = fb.param(0);
        let slot = fb.create_slot(32, 16);
        fb.switch_to_block(bb0);
        let dst = fb.addr_of_slot(slot);
        let dead_val = fb.const_int(TypeId::I64, 123);
        let z8 = fb.const_int(TypeId::I8, 0);
        let len32 = fb.const_int(TypeId::I64, 32);
        fb.store(dst, dead_val, 8);
        fb.memset(dst, z8, len32, 16, false);
        fb.memcpy(dst, src_ptr, len32, 1, false);
        let out = fb.load(dst, TypeId::I64, 8);
        fb.ret(&[out]);
        fb.finish();
    }
    // 2) Self-overlapping Memmove(p, p, 8) must keep earlier Store(p, 77).
    let fid_self = mb.declare_function(
        "self_memmove_keeps_store",
        vec![],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid_self);
        let bb0 = fb.create_block();
        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(bb0);
        let p = fb.addr_of_slot(slot);
        let v77 = fb.const_int(TypeId::I64, 77);
        let len8 = fb.const_int(TypeId::I64, 8);
        fb.store(p, v77, 8);
        fb.memmove(p, p, len8, 8, false);
        let out = fb.load(p, TypeId::I64, 8);
        fb.ret(&[out]);
        fb.finish();
    }
    // 3) Volatile Memset overwritten by Store must survive.
    let fid_vol = mb.declare_function(
        "volatile_memset_kept",
        vec![],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid_vol);
        let bb0 = fb.create_block();
        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(bb0);
        let p = fb.addr_of_slot(slot);
        let z8 = fb.const_int(TypeId::I8, 0);
        let len8 = fb.const_int(TypeId::I64, 8);
        let v9 = fb.const_int(TypeId::I64, 9);
        fb.memset(p, z8, len8, 8, true);
        fb.store(p, v9, 8);
        let out = fb.load(p, TypeId::I64, 8);
        fb.ret(&[out]);
        fb.finish();
    }
    // 4) Overwritten Memcpy(tmp, src, 8) followed by Memset(tmp, 0, 8) is killed.
    let fid_dead_cp = mb.declare_function(
        "dead_memcpy_before_memset",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid_dead_cp);
        let bb0 = fb.create_block();
        let src_ptr = fb.param(0);
        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(bb0);
        let p = fb.addr_of_slot(slot);
        let z8 = fb.const_int(TypeId::I8, 0);
        let len8 = fb.const_int(TypeId::I64, 8);
        fb.memcpy(p, src_ptr, len8, 1, false);
        fb.memset(p, z8, len8, 8, false);
        let out = fb.load(p, TypeId::I64, 8);
        fb.ret(&[out]);
        fb.finish();
    }

    let mut module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    diff_check_pass(&module, &DseAdcePass, fid_self, &[], cfg.clone(), InterpConfig::default())
        .expect("self memmove must preserve preceding store");

    let mut analyses = FunctionAnalysisCache::default();
    for f_id in [fid, fid_self, fid_vol, fid_dead_cp] {
        DseAdcePass
            .run(module.defined_func_mut(f_id).unwrap(), None, &cfg, &mut analyses)
            .expect("DseAdcePass must succeed");
    }
    wz_ir::verify_module(&module).expect("module must verify after DSE");

    let ops_of = |id: FuncId| -> Vec<Opcode> {
        let f = module.defined_func(id).unwrap();
        f.block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .filter(|op| {
                matches!(
                    op,
                    Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove
                )
            })
            .collect()
    };
    assert_eq!(ops_of(fid), vec![Opcode::Memcpy]);
    assert_eq!(ops_of(fid_self), vec![Opcode::Store, Opcode::Memmove]);
    assert_eq!(ops_of(fid_vol), vec![Opcode::Memset, Opcode::Store]);
    assert_eq!(ops_of(fid_dead_cp), vec![Opcode::Memset]);
}

#[test]
fn dse_cascades_deep_unread_noescape_chain_and_multiword_slots() {
    // Create 72 stack slots (> 64, exercising the multi-word SlotBitSets path)
    // chained in a 24-deep unread copy cascade (exceeding the old 16-iteration cap!),
    // plus one live slot that must survive, and a bucketed overwritten store test.
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function(
        "deep_cascade",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let bb0 = fb.create_block();
        let slots: Vec<SlotId> = (0..72).map(|_| fb.create_slot(8, 8)).collect();
        fb.switch_to_block(bb0);

        let len8 = fb.const_int(TypeId::I64, 8);
        // 24-deep dead cascade on slots 48..72 (slot 71 is never read).
        let mut prev = fb.addr_of_slot(slots[48]);
        fb.store(prev, x, 8);
        for &s in &slots[49..72] {
            let next = fb.addr_of_slot(s);
            fb.memcpy(next, prev, len8, 8, false);
            prev = next;
        }

        // Live slots 0 and 1 with interleaved overwritten stores and disjoint loads.
        let p0 = fb.addr_of_slot(slots[0]);
        let p1 = fb.addr_of_slot(slots[1]);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.store(p0, c1, 8); // overwritten by store(p0, x) despite load(p1)
        fb.store(p1, c2, 8);
        let v1 = fb.load(p1, TypeId::I64, 8); // disjoint from p0!
        fb.store(p0, x, 8);
        let v0 = fb.load(p0, TypeId::I64, 8);
        let sum = fb.add(v0, v1);
        fb.ret(&[sum]);
        fb.finish();
    }

    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &DseAdcePass,
        fid,
        &[wz_ir::InterpValue::i64(40)],
        cfg,
        InterpConfig::default(),
    )
    .expect("diff_check_pass must preserve semantics");

    let f = after.defined_func(fid).unwrap();
    let mem_writes: Vec<Opcode> = f
        .block_insts(BlockId::new(0))
        .map(|iid| f.insts[iid.index()].op)
        .filter(|op| {
            matches!(
                op,
                Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove
            )
        })
        .collect();
    // Entire 24-deep cascade + overwritten store to p0 must be gone, leaving only
    // the 2 live stores (p1 = 2, p0 = x).
    assert_eq!(mem_writes, vec![Opcode::Store, Opcode::Store]);
}

#[test]
fn adce_deletes_dead_nonvolatile_loads_and_preserves_volatile_and_live_loads() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function(
        "vec_drop_noop_loads",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let ptr = fb.param(0);
        fb.switch_to_block(bb0);
        let off8 = fb.const_int(TypeId::I64, 8);
        let p8 = fb.ptr_offset(ptr, off8);
        // Dead non-volatile loads (mirrors no-op Vec<u8>::drop field loads) must be swept
        // along with their now-dead `PtrOffset`.
        let _dead1 = fb.load(p8, TypeId::I64, 8);
        let _dead2 = fb.load(ptr, TypeId::I64, 8);
        // Dead volatile load MUST remain live.
        let _vol = fb.load_with_flags(ptr, TypeId::I64, 8, InstFlags::VOLATILE);
        // Live non-volatile load fed to `Return` MUST remain live.
        let live = fb.load(ptr, TypeId::I64, 8);
        fb.ret(&[live]);
        fb.finish();
    }
    let mut bytes = 11u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(&22u64.to_le_bytes());
    let g = mb.add_data("vec_buf", 8, wz_ir::DataSection::Data, bytes);
    let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let gp = fb.addr_of_data(g);
        let res = fb.call(fid, &[gp], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &DseAdcePass,
        entry,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("diff_check_pass must pass");

    let f = after.defined_func(fid).unwrap();
    let load_count = f
        .block_insts(BlockId::new(0))
        .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
        .count();
    let ptr_off_count = f
        .block_insts(BlockId::new(0))
        .filter(|&iid| f.insts[iid.index()].op == Opcode::PtrOffset)
        .count();
    assert_eq!(load_count, 2, "only the volatile load and live load must remain");
    assert_eq!(ptr_off_count, 0, "dead PtrOffset feeding only deleted load must be swept");
}

#[test]
fn adce_sweeps_orphaned_lifetime_markers_for_dead_slots_and_preserves_live_ones() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function(
        "orphaned_lifetimes",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let dead_slot = fb.create_slot(32, 8);
        let live_slot = fb.create_slot(8, 8);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        // Dead slot: only orphaned lifetime markers (zero live `AddrOfSlot` uses).
        fb.lifetime_start(dead_slot);
        fb.lifetime_end(dead_slot);
        // Live slot: accessed via `AddrOfSlot` + `Store`/`Load`.
        fb.lifetime_start(live_slot);
        let p = fb.addr_of_slot(live_slot);
        fb.store(p, x, 8);
        let v = fb.load(p, TypeId::I64, 8);
        fb.lifetime_end(live_slot);
        fb.ret(&[v]);
        fb.finish();
    }
    let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let c42 = fb.const_int(TypeId::I64, 42);
        let r = fb.call(fid, &[c42], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &DseAdcePass,
        entry,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("diff_check_pass must pass");
    let f = after.defined_func(fid).unwrap();
    let mut dead_markers = 0usize;
    let mut live_markers = 0usize;
    for iid in f.block_insts(BlockId::new(0)) {
        let inst = f.insts[iid.index()];
        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            let sid = SlotId::new(f.inst_raw_operands(&inst)[0]);
            if sid == SlotId::new(0) {
                dead_markers += 1;
            } else if sid == SlotId::new(1) {
                live_markers += 1;
            }
        }
    }
    assert_eq!(dead_markers, 0, "orphaned lifetimes for dead slot must be swept");
    assert_eq!(live_markers, 2, "lifetimes for live slot must be preserved");
}

#[test]
fn dse_forwards_noescape_memcpy_chain_and_deletes_roundtrip() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function(
        "copy_chain_and_roundtrip",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let tmp1 = fb.create_slot(64, 8);
        let tmp2 = fb.create_slot(64, 8);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let dst = fb.param(0);
        let src = fb.param(1);
        let sz = fb.const_int(TypeId::I64, 64);
        let p1 = fb.addr_of_slot(tmp1);
        let p2 = fb.addr_of_slot(tmp2);
        // Chain: src -> tmp1 -> dst
        fb.memcpy(p1, src, sz, 8, false);
        fb.memcpy(dst, p1, sz, 8, false);
        // Roundtrip: dst -> tmp2 -> dst (must be deleted completely)
        fb.memcpy(p2, dst, sz, 8, false);
        fb.memcpy(dst, p2, sz, 8, false);
        let v = fb.load(dst, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }
    let f_mut = mb.module_mut().defined_func_mut(fid).unwrap();
    f_mut.values[0].flags = f_mut.values[0].flags.union(ValueFlags::NO_ALIAS);
    f_mut.values[1].flags = f_mut.values[1]
        .flags
        .union(ValueFlags::NO_ALIAS)
        .union(ValueFlags::READ_ONLY);

    let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let s_in = fb.create_slot(64, 8);
        let s_out = fb.create_slot(64, 8);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let pin = fb.addr_of_slot(s_in);
        let pout = fb.addr_of_slot(s_out);
        let c99 = fb.const_int(TypeId::I64, 99);
        let z = fb.const_int(TypeId::I8, 0);
        let sz = fb.const_int(TypeId::I64, 64);
        fb.memset(pin, z, sz, 8, false);
        fb.store(pin, c99, 8);
        let r = fb.call(fid, &[pout, pin], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &DseAdcePass,
        entry,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("diff_check_pass must pass");
    let f = after.defined_func(fid).unwrap();
    let copies = f
        .block_insts(BlockId::new(0))
        .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
        .count();
    assert_eq!(copies, 1, "chain + roundtrip must collapse to a single direct memcpy");
}

#[test]
fn dse_sret_nrvo_and_slot_to_slot_nrvo_eliminate_large_copies() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let callee = mb.declare_function(
        "build_struct_sret",
        vec![TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(callee);
        let local = fb.create_slot(128, 8);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let sret = fb.param(0);
        let val = fb.param(1);
        let lp = fb.addr_of_slot(local);
        let z = fb.const_int(TypeId::I8, 0);
        let sz = fb.const_int(TypeId::I64, 128);
        fb.lifetime_start(local);
        fb.memset(lp, z, sz, 8, false);
        fb.store(lp, val, 8);
        fb.memcpy(sret, lp, sz, 8, false);
        fb.lifetime_end(local);
        fb.ret(&[]);
        fb.finish();
    }
    {
        let f_mut = mb.module_mut().defined_func_mut(callee).unwrap();
        f_mut.sig = f_mut
            .sig
            .clone()
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
        f_mut.values[0].flags = f_mut.values[0].flags.union(ValueFlags::NO_ALIAS);
    }

    let caller = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(caller);
        let out_sret = fb.create_slot(128, 8);
        let tmp = fb.create_slot(128, 8);
        let dst = fb.create_slot(128, 8);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        fb.switch_to_block(bb0);
        let sp = fb.addr_of_slot(out_sret);
        let tp = fb.addr_of_slot(tmp);
        let dp = fb.addr_of_slot(dst);
        let c123 = fb.const_int(TypeId::I64, 123);
        let z = fb.const_int(TypeId::I8, 0);
        let sz = fb.const_int(TypeId::I64, 128);
        fb.call(callee, &[sp, c123], TypeId::VOID, None, None);
        let from_callee = fb.load(sp, TypeId::I64, 8);
        fb.memset(tp, z, sz, 8, false);
        fb.store(tp, from_callee, 8);
        fb.memcpy(dp, tp, sz, 8, false);
        fb.jump(bb1);

        fb.switch_to_block(bb1);
        let v = fb.load(dp, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &DseAdcePass,
        caller,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("diff_check_pass must pass");
    let f_callee = after.defined_func(callee).unwrap();
    assert!(
        !f_callee
            .block_insts(BlockId::new(0))
            .any(|iid| f_callee.insts[iid.index()].op == Opcode::Memcpy),
        "sret NRVO must eliminate the final memcpy in callee"
    );
    let f_caller = after.defined_func(caller).unwrap();
    assert!(
        !f_caller
            .block_insts(BlockId::new(0))
            .any(|iid| f_caller.insts[iid.index()].op == Opcode::Memcpy),
        "slot-to-slot NRVO must eliminate the disjoint 128-byte memcpy in caller"
    );
}
