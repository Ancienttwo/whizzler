use super::*;
use crate::lto::{merge::select_with_body_check, select_reachable_modules_with_dedup};
use crate::pre_lto::{WzModuleMeta, encode_wzlt_bundle_with_meta};
use wz_ir::{
    DataSection, FuncId, GlobalRef, Module, Signature, TypeId, Visibility, builder::ModuleBuilder,
};
use wz_target::CallingConv;

fn define(m: &mut ModuleBuilder, name: &str, linkage: IrLinkage, calls: &[FuncId]) -> FuncId {
    let id = m.declare_function(name, vec![], vec![], CallingConv::Aapcs64);
    m.module_mut().defined_func_mut(id).unwrap().meta.linkage = linkage;
    let mut b = m.build_function(id);
    let entry = b.create_block();
    b.switch_to_block(entry);
    for &callee in calls {
        b.call(callee, &[], TypeId::VOID, None, None);
    }
    b.ret(&[]);
    b.finish();
    id
}

fn member(module: Module, meta: WzModuleMeta) -> PendingWzirMember {
    let bytes = encode_wzlt_bundle_with_meta(&module, &meta, false).unwrap();
    PendingWzirMember {
        member_name: "fixture".into(),
        summary: Some(decode_wzlt_reach_summary(&bytes).unwrap()),
        bytes,
    }
}

fn input(ir: Module, meta: WzModuleMeta) -> LtoInputModule {
    LtoInputModule {
        is_local: false,
        crate_name: "fixture".into(),
        ir,
        meta,
    }
}

fn builder() -> ModuleBuilder {
    ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap())
}

#[test]
fn selective_decode_matches_eager_after_exact_reachability() {
    let mut m = builder();
    define(&mut m, "unused_global", IrLinkage::External, &[]);
    let ext = m.declare_extern(
        "other",
        Signature::new(vec![], vec![], CallingConv::Aapcs64),
    );
    define(&mut m, "unused_local", IrLinkage::Internal, &[]);
    let nested = define(&mut m, "nested", IrLinkage::Private, &[ext]);
    let entry = define(&mut m, "entry", IrLinkage::External, &[nested]);
    m.add_alias("exported", entry, IrLinkage::External, Visibility::Default);
    let target = define(&mut m, "callback", IrLinkage::Internal, &[]);
    let table = m.add_data("vtable", 8, DataSection::Rodata, vec![0; 8]);
    m.add_data_reloc(table, 0, GlobalRef::Func(target), 0);
    let init = define(&mut m, "init", IrLinkage::Private, &[]);
    let mut meta = WzModuleMeta::default();
    meta.used_symbols.push("vtable".into());
    meta.fn_link_sections.insert(init, ".init_array".into());
    let first = member(m.finish(), meta);
    let mut other = builder();
    define(&mut other, "other", IrLinkage::External, &[]);
    define(&mut other, "nested", IrLinkage::Private, &[]);
    let second = member(other.finish(), WzModuleMeta::default());
    let members = [first, second];
    let roots = HashSet::from(["_exported".to_string()]);
    let summaries = members
        .iter()
        .map(|m| m.summary.as_ref().unwrap())
        .collect::<Vec<_>>();
    let (live, plans) = select_rlib_definitions(&[], &summaries, &roots, true);
    assert_eq!(live, [true, true]);
    let mut eager = vec![];
    let mut selective = vec![];
    let mut masks = vec![];
    for (member, plan) in members.iter().zip(plans) {
        let (full, full_meta) = decode_wzlt_bundle_full(&member.bytes).unwrap();
        let (ir, meta, mask) = plan.decode(member).unwrap();
        assert_eq!(meta, full_meta);
        assert_eq!(ir.func_index, full.func_index);
        for ((f, original), &skipped) in ir.functions.iter().zip(&full.functions).zip(&mask) {
            if skipped {
                assert!(f.blocks.is_empty() && f.insts.is_empty());
                assert_eq!(f.id, original.id);
            } else {
                assert_eq!(f, original);
            }
        }
        masks.push(mask);
        eager.push(input(full, full_meta));
        selective.push(input(ir, meta));
    }
    assert_eq!(masks[0], [true, true, false, false, false, false]);
    assert_eq!(masks[1], [false, true]);
    let expected = select_reachable_modules_with_dedup(eager, &roots, false);
    let got = select_with_body_check(selective, &roots, false, &masks).unwrap();
    assert_eq!(got.len(), 2);
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(expected) {
        assert_eq!(a.ir, b.ir);
        assert_eq!(a.meta, b.meta);
    }
}

#[test]
fn stale_summary_cannot_send_a_placeholder_to_the_optimizer() {
    let mut m = builder();
    let hidden = define(&mut m, "hidden", IrLinkage::Private, &[]);
    define(&mut m, "entry", IrLinkage::External, &[hidden]);
    let mut pm = member(m.finish(), WzModuleMeta::default());
    pm.summary.as_mut().unwrap().def_local_refs.clear();
    let roots = HashSet::from(["entry".to_string()]);
    let (_, plans) = select_rlib_definitions(&[], &[pm.summary.as_ref().unwrap()], &roots, true);
    let (ir, meta, mask) = plans[0].decode(&pm).unwrap();
    assert_eq!(mask, [true, false]);
    assert!(select_with_body_check(vec![input(ir, meta)], &roots, false, &[mask]).is_none());
    let (ir, meta, mask) = BodySelection::default().decode(&pm).unwrap();
    assert!(mask.is_empty());
    let live = select_reachable_modules_with_dedup(vec![input(ir, meta)], &roots, false);
    assert_eq!(live[0].ir.functions.len(), 2);
}

#[test]
fn assembly_and_legacy_members_stay_eager_and_envelope_is_verified() {
    let mut m = builder();
    m.add_global_asm(".text");
    define(&mut m, "unreferenced", IrLinkage::Private, &[]);
    let mut pm = member(m.finish(), WzModuleMeta::default());
    let (live, plans) =
        select_rlib_definitions(&[], &[pm.summary.as_ref().unwrap()], &HashSet::new(), true);
    assert_eq!(live, [true]);
    let (ir, _, mask) = plans[0].decode(&pm).unwrap();
    assert!(mask.is_empty());
    assert!(!ir.functions[0].blocks.is_empty());
    pm.summary = None;
    assert_eq!(BodySelection::default().decode(&pm).unwrap().0, ir);
    let mid = pm.bytes.len() / 2;
    pm.bytes[mid] ^= 1;
    assert!(plans[0].decode(&pm).is_err());
}
