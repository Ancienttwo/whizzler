//! Allocator shim synthesis (`ExtraBackendMethods::codegen_allocator`) into
//! verified `wz-ir` functions.

use rustc_ast::expand::allocator::{
    AllocatorMethod, AllocatorTy, NO_ALLOC_SHIM_IS_UNSTABLE, default_fn_name, global_fn_name,
};
use rustc_hir::def_id::LOCAL_CRATE;
use rustc_middle::ty::TyCtxt;
use rustc_symbol_mangling::mangle_internal_symbol;

use wz_ir::builder::FunctionBuilder;
use wz_ir::{CallingConv, FunctionMeta, Linkage, Module, Signature, TrapCode, TypeId, Visibility};

use crate::cx::WzModule;
use crate::rustc_compat::{CrateType, target_spec_from_sess};
use crate::win_dll::should_dllexport_symbol;

fn allocator_input_types(ty: AllocatorTy, usize_ty: TypeId, out: &mut Vec<TypeId>) {
    match ty {
        AllocatorTy::Layout => {
            out.push(usize_ty);
            out.push(usize_ty);
        }
        AllocatorTy::Ptr | AllocatorTy::ResultPtr => out.push(TypeId::PTR),
        AllocatorTy::Usize => out.push(usize_ty),
        AllocatorTy::Unit | AllocatorTy::Never => {}
    }
}

fn allocator_output_types(ty: AllocatorTy, usize_ty: TypeId) -> Vec<TypeId> {
    match ty {
        AllocatorTy::Layout => vec![usize_ty, usize_ty],
        AllocatorTy::Ptr | AllocatorTy::ResultPtr => vec![TypeId::PTR],
        AllocatorTy::Usize => vec![usize_ty],
        AllocatorTy::Unit | AllocatorTy::Never => Vec::new(),
    }
}

/// Generate the allocator shim module forwarding `__rust_*` symbols to `__rdl_*`
/// and defining the `__rust_no_alloc_shim_is_unstable_v2` marker symbol.
pub fn codegen_allocator_module(
    tcx: TyCtxt<'_>,
    module_name: &str,
    methods: &[AllocatorMethod],
) -> WzModule {
    let target = target_spec_from_sess(tcx.sess);
    let usize_ty = if tcx.sess.target.pointer_width == 32 {
        TypeId::I32
    } else {
        TypeId::I64
    };

    let mut module = Module::new(target);

    for method in methods {
        let from_name = mangle_internal_symbol(tcx, &global_fn_name(method.name));
        let to_name = mangle_internal_symbol(tcx, &default_fn_name(method.name));

        let mut params = Vec::new();
        for inp in method.inputs {
            allocator_input_types(inp.ty, usize_ty, &mut params);
        }
        let returns = allocator_output_types(method.output, usize_ty);

        let sig = Signature::new(params, returns.clone(), CallingConv::C);

        let target_fid = module.declare_extern_func(to_name, sig.clone());
        let mut meta = FunctionMeta::new(target.features);
        meta.linkage = Linkage::External;
        meta.visibility = Visibility::Default;
        let shim_fid = module.define_function(from_name, sig.clone(), Some(meta));

        let func = module
            .defined_func_mut(shim_fid)
            .expect("just defined allocator shim");
        let mut fb = FunctionBuilder::new(func);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let arg_vals: Vec<_> = (0..sig.params.len()).map(|i| fb.param(i)).collect();

        if matches!(method.output, AllocatorTy::Never) {
            let _ = fb.call(target_fid, &arg_vals, TypeId::VOID, None, None);
            fb.trap(TrapCode::Abort);
        } else {
            // Emit a direct sibling tail call (`b __rdl_*` / `jmp __rdl_*`) since caller and
            // callee have identical `CallingConv::C` signatures and zero local stack slots.
            fb.tail_call(target_fid, &arg_vals, None);
        }
        fb.finish();
    }

    // Emit the `__rust_no_alloc_shim_is_unstable_v2` marker function required by liballoc.
    let unstable_marker_name = mangle_internal_symbol(tcx, NO_ALLOC_SHIM_IS_UNSTABLE);
    let marker_sig = Signature::new(Vec::new(), Vec::new(), CallingConv::C);
    let mut marker_meta = FunctionMeta::new(target.features);
    marker_meta.linkage = Linkage::External;
    marker_meta.visibility = Visibility::Default;
    let marker_fid = module.define_function(unstable_marker_name, marker_sig, Some(marker_meta));
    {
        let func = module
            .defined_func_mut(marker_fid)
            .expect("just defined marker fn");
        let mut fb = FunctionBuilder::new(func);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        fb.ret(&[]);
        fb.finish();
    }

    let mut wz_mod = WzModule::from_ir(module_name.to_string(), module);
    mark_allocator_dllexports(
        &mut wz_mod,
        tcx.crate_types(),
        tcx.is_compiler_builtins(LOCAL_CRATE),
    );
    wz_mod
}

/// Records Windows `dllexport` entries for all locally defined external allocator shims
/// (`__rust_alloc`, `__rust_dealloc`, `__rust_realloc`, `__rust_alloc_zeroed`,
/// `__rust_alloc_error_handler`, `__rust_no_alloc_shim_is_unstable_v2`, etc.) when
/// building a Windows DLL crate (`dylib` / `cdylib` / `proc-macro`).
fn mark_allocator_dllexports(
    wz_mod: &mut WzModule,
    crate_types: &[CrateType],
    is_compiler_builtins: bool,
) {
    let target = wz_mod.ir.target;
    for func in &wz_mod.ir.functions {
        if should_dllexport_symbol(
            &target,
            crate_types,
            is_compiler_builtins,
            func.meta.linkage,
            func.meta.visibility,
            true,
        ) {
            wz_mod.dllexport_funcs.insert(func.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_target::TargetSpec;

    fn sample_allocator_module(triple: &str) -> WzModule {
        let target = TargetSpec::parse(triple).unwrap();
        let mut ir = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C);
        for name in [
            "__rust_alloc",
            "__rust_dealloc",
            "__rust_realloc",
            "__rust_alloc_zeroed",
            "__rust_alloc_error_handler",
            "__rust_no_alloc_shim_is_unstable_v2",
        ] {
            let mut meta = FunctionMeta::new(target.features);
            meta.linkage = Linkage::External;
            meta.visibility = Visibility::Default;
            ir.define_function(name, sig.clone(), Some(meta));
        }
        WzModule::from_ir("allocator_shim".to_owned(), ir)
    }

    #[test]
    fn windows_dylib_exports_all_defined_allocator_shims() {
        let mut win_dylib = sample_allocator_module("x86_64-pc-windows-msvc");
        mark_allocator_dllexports(&mut win_dylib, &[CrateType::Dylib], false);
        assert_eq!(win_dylib.dllexport_funcs.len(), 6);
        for func in &win_dylib.ir.functions {
            assert!(win_dylib.dllexport_funcs.contains(&func.id));
        }

        // Non-DLL Windows crates, compiler-builtins, and Unix dylibs do not mark dllexport.
        let mut win_rlib = sample_allocator_module("x86_64-pc-windows-msvc");
        mark_allocator_dllexports(&mut win_rlib, &[CrateType::Rlib], false);
        assert!(win_rlib.dllexport_funcs.is_empty());

        let mut win_builtins = sample_allocator_module("x86_64-pc-windows-msvc");
        mark_allocator_dllexports(&mut win_builtins, &[CrateType::Dylib], true);
        assert!(win_builtins.dllexport_funcs.is_empty());

        let mut linux_dylib = sample_allocator_module("x86_64-unknown-linux-gnu");
        mark_allocator_dllexports(&mut linux_dylib, &[CrateType::Dylib], false);
        assert!(linux_dylib.dllexport_funcs.is_empty());
    }
}
