//! Object-emission LLVM intrinsic extern pruning/rejection.

use rustc_hash::FxHashSet;
use wz_obj::{ObjSymbolId, ObjectModule};

fn is_llvm_intrinsic_extern_name(name: &str) -> bool {
    name.trim_start_matches('\x01').starts_with("llvm.")
}

/// Ensures no undefined `llvm.*` intrinsic symbol can ever leak into an emitted object:
/// - Unreferenced `llvm.*` extern declarations (e.g. left over from `get_fn` on an
///   inlined/lowered intrinsic) are pruned cleanly.
/// - Any `llvm.*` extern symbol actually referenced by a relocation, alias, unwind
///   record, or `#[used]` entry fails closed immediately.
pub fn prune_or_reject_llvm_extern_symbols(obj: &mut ObjectModule) -> Result<(), String> {
    if !obj
        .extern_symbols
        .iter()
        .any(|s| is_llvm_intrinsic_extern_name(&s.name))
    {
        return Ok(());
    }

    let mut referenced: FxHashSet<ObjSymbolId> = FxHashSet::default();
    if let Some(p) = obj.personality {
        referenced.insert(p);
    }
    for &id in &obj.retained_symbols {
        referenced.insert(id);
    }
    for alias in &obj.function_aliases {
        referenced.insert(alias.target);
    }
    for alias in &obj.data_aliases {
        referenced.insert(alias.target);
    }
    for data in &obj.data {
        for r in &data.relocs {
            referenced.insert(r.symbol);
        }
    }
    for func in &obj.functions {
        for r in &func.relocs {
            referenced.insert(r.symbol);
        }
        if let Some(ref unwind) = func.unwind {
            let record_lsda = |lsda: &wz_obj::ItaniumLsda, refs: &mut FxHashSet<ObjSymbolId>| {
                for sym in lsda.type_table.iter().flatten() {
                    refs.insert(*sym);
                }
            };
            let record_seh =
                |seh: &wz_obj::MsvcSehFuncInfo, refs: &mut FxHashSet<ObjSymbolId>| {
                    for u in &seh.unwind_map {
                        if let Some(a) = u.action {
                            refs.insert(a);
                        }
                    }
                    for tb in &seh.try_blocks {
                        for h in &tb.handlers {
                            if let Some(td) = h.type_desc {
                                refs.insert(td);
                            }
                            refs.insert(h.catch_handler);
                        }
                    }
                };
            match unwind {
                wz_obj::UnwindRecord::DwarfCfi {
                    lsda, personality, ..
                }
                | wz_obj::UnwindRecord::MachoCompact {
                    lsda, personality, ..
                }
                | wz_obj::UnwindRecord::CoffGccSeh {
                    lsda,
                    handler: personality,
                    ..
                } => {
                    if let Some(p) = personality {
                        referenced.insert(*p);
                    }
                    if let Some(l) = lsda {
                        record_lsda(l, &mut referenced);
                    }
                }
                wz_obj::UnwindRecord::Win64Unwind {
                    handler,
                    seh_func_info,
                    chained_parent,
                    ..
                } => {
                    if let Some(h) = handler {
                        referenced.insert(*h);
                    }
                    if let Some(p) = chained_parent {
                        referenced.insert(*p);
                    }
                    if let Some(seh) = seh_func_info {
                        record_seh(seh, &mut referenced);
                    }
                }
                wz_obj::UnwindRecord::WinArm64Unwind {
                    handler,
                    seh_func_info,
                    ..
                } => {
                    if let Some(h) = handler {
                        referenced.insert(*h);
                    }
                    if let Some(seh) = seh_func_info {
                        record_seh(seh, &mut referenced);
                    }
                }
            }
        }
    }

    for ext in &obj.extern_symbols {
        if is_llvm_intrinsic_extern_name(&ext.name) && referenced.contains(&ext.id) {
            return Err(format!(
                "wz-core: unresolved LLVM intrinsic `{}` escaped lowering",
                ext.name
            ));
        }
    }
    obj.extern_symbols
        .retain(|ext| !is_llvm_intrinsic_extern_name(&ext.name));
    Ok(())
}
