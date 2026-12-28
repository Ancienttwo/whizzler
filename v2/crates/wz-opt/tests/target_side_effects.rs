//! Optimizer regressions for opaque target-specific operations.
use wz_ir::sve::{SveData, SveOpCode};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, CallingConv, ICmpPred, ModuleBuilder, Opcode, PRED_NONE,
    TargetSpec, TypeId, verify_module,
};
use wz_opt::OptLevel;
use wz_opt::passes::{CfgSimplifyPass, LicmPass};
use wz_opt::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
use wz_target::{Arm64Features, CpuFeatures};

#[test]
fn scalar_load_observes_each_sve_store() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "acc",
        vec![TypeId::PTR, TypeId::NXV4_I32, TypeId::NXV4_I1, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::C,
    );
    let (ph, hdr);
    {
        let mut fb = mb.build_function(fid);
        let (ptr, v, pg, n) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        ph = fb.create_block();
        hdr = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(ph);
        let zero = fb.const_zero(TypeId::I32);
        let one = fb.const_int(TypeId::I32, 1);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (ip, i) = fb.phi(TypeId::I32, &[(ph, zero)]);
        let (ap, acc) = fb.phi(TypeId::I32, &[(ph, zero)]);
        // With *ptr = 1, lane zero storing 7, and n = 2, the sum must be 8.
        let load = fb.load(ptr, TypeId::I32, 4);
        let next = fb.add(acc, load);
        fb.sve_op(
            SveData::from_op(SveOpCode::St1, PRED_NONE, 0, 0),
            &[v, pg, ptr],
            TypeId::VOID,
        );
        let ni = fb.add(i, one);
        let cond = fb.icmp(ICmpPred::Ult, ni, n);
        fb.add_phi_incoming(ip, hdr, ni);
        fb.add_phi_incoming(ap, hdr, next);
        fb.branch(cond, hdr, exit);
        fb.switch_to_block(exit);
        fb.ret(&[next]);
        fb.finish();
    }
    let mut module = mb.finish();
    module.functions[0].meta.target_features = CpuFeatures::AArch64(Arm64Features {
        sve: true,
        ..Arm64Features::baseline()
    });
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let mut f = module.defined_func(fid).unwrap().clone();
    LicmPass
        .run(
            &mut f,
            Some(&module),
            &cfg,
            &mut FunctionAnalysisCache::default(),
        )
        .unwrap();
    assert!(
        f.block_insts(hdr)
            .any(|iid| f.insts[iid.index()].op == Opcode::Load)
    );
    module.functions[0] = f;
    verify_module(&module).unwrap();
}

#[test]
fn asm_goto_targets_survive_block_compaction() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "test",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(fid);
        let e = fb.create_block();
        let dead = fb.create_block();
        let ft = fb.create_block();
        let lbl = fb.create_block();
        fb.switch_to_block(e);
        let asm = AsmData {
            template: "test {0}, {0}; jnz {1}".into(),
            operands: vec![
                AsmOperandKind::In {
                    constraint: "reg".into(),
                    value: fb.param(0),
                },
                AsmOperandKind::Label(0),
            ],
            clobbers: vec![],
            options: AsmOptions::default(),
        };
        fb.inline_asm_br(asm, TypeId::VOID, Some(ft), &[lbl]);
        fb.switch_to_block(dead);
        fb.unreachable();
        fb.switch_to_block(ft);
        let a = fb.const_int(TypeId::I64, 11);
        fb.ret(&[a]);
        fb.switch_to_block(lbl);
        let b = fb.const_int(TypeId::I64, 42);
        fb.ret(&[b]);
        fb.finish();
    }
    let mut m = mb.finish();
    verify_module(&m).unwrap();
    let mut f = m.defined_func(fid).unwrap().clone();
    CfgSimplifyPass
        .run(
            &mut f,
            Some(&m),
            &OptPipelineConfig::for_level(OptLevel::Default, target),
            &mut FunctionAnalysisCache::default(),
        )
        .unwrap();
    assert_eq!(
        f.inst_raw_operands(&f.insts[f.blocks[0].last_inst.index()]),
        &[1, 2]
    );
    m.functions[0] = f;
    verify_module(&m).unwrap();
}
