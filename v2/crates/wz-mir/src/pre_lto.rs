//! Thin `WZLT` v1 pre-LTO serialization facade delegating to `libwhizzler_core`
//! plus `WzModuleBuffer` implementing `rustc_codegen_ssa::traits::ModuleBufferMethods`.

use std::sync::{Arc, OnceLock};

use rustc_codegen_ssa::traits::ModuleBufferMethods;
use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{DataId, FuncId, Linkage, Module, Visibility, decode_module};

use crate::core_ffi::{
    core_lib, decode_wz_module_wire, encode_wz_module_parts_wire, encode_wz_module_wire,
};
use crate::cx::WzModule;

/// Complete side-table metadata preserved alongside `wz_ir::Module` inside `WZLT` v1 bundles.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WzModuleMeta {
    pub module_name: String,
    pub extern_data: FxHashSet<DataId>,
    pub dllimport_funcs: FxHashSet<FuncId>,
    pub dllimport_data: FxHashSet<DataId>,
    pub dllexport_funcs: FxHashSet<FuncId>,
    pub dllexport_data: FxHashSet<DataId>,
    pub fn_link_sections: FxHashMap<FuncId, String>,
    pub data_link_sections: FxHashMap<DataId, String>,
    pub fn_aligns: FxHashMap<FuncId, u32>,
    pub data_aliases: Vec<(DataId, DataId, Linkage, Visibility)>,
    pub used_symbols: Vec<String>,
    pub pre_lto_optimized: bool,
}

impl WzModuleMeta {
    pub fn from_module(module: &WzModule) -> Self {
        let is_deferred_lazy = module.ir.global_asm.is_empty()
            && module
                .target_machine
                .as_ref()
                .is_some_and(|tm| tm.lazy_rlib || tm.defer_local_codegen);
        Self {
            module_name: module.name.clone(),
            extern_data: module.extern_data.clone(),
            dllimport_funcs: module.dllimport_funcs.clone(),
            dllimport_data: module.dllimport_data.clone(),
            dllexport_funcs: module.dllexport_funcs.clone(),
            dllexport_data: module.dllexport_data.clone(),
            fn_link_sections: module.fn_link_sections.clone(),
            data_link_sections: module.data_link_sections.clone(),
            fn_aligns: module.fn_aligns.clone(),
            data_aliases: module.data_aliases.clone(),
            used_symbols: module.used_symbols.clone(),
            pre_lto_optimized: module.pre_lto_only && !is_deferred_lazy,
        }
    }

    pub fn apply_to(self, module: &mut WzModule) {
        module.extern_data = self.extern_data;
        module.dllimport_funcs = self.dllimport_funcs;
        module.dllimport_data = self.dllimport_data;
        module.dllexport_funcs = self.dllexport_funcs;
        module.dllexport_data = self.dllexport_data;
        module.fn_link_sections = self.fn_link_sections;
        module.data_link_sections = self.data_link_sections;
        module.fn_aligns = self.fn_aligns;
        module.data_aliases = self.data_aliases;
        module.used_symbols = self.used_symbols;
    }
}

/// Symbol summary stored in `RecordKind::ModuleSummary` for ThinLTO and cross-crate indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleSymbolSummary {
    pub module_name: String,
    pub defined_funcs: Vec<String>,
    pub extern_funcs: Vec<String>,
    pub defined_data: Vec<String>,
    pub used_symbols: Vec<String>,
    pub nounwind_funcs: Vec<String>,
}

/// Serialized module buffer returned by `WriteBackendMethods::serialize_module`.
pub struct WzModuleBuffer {
    wire: OnceLock<Vec<u8>>,
    live: Option<Arc<WzModule>>,
    is_thin: bool,
}

impl WzModuleBuffer {
    pub fn from_module(module: WzModule, is_thin: bool) -> Self {
        Self {
            wire: OnceLock::new(),
            live: Some(Arc::new(module)),
            is_thin,
        }
    }

    pub fn from_bytes(wire: Vec<u8>) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(wire);
        Self {
            wire: cell,
            live: None,
            is_thin: false,
        }
    }

    pub fn live_module(&self) -> Option<&Arc<WzModule>> {
        self.live.as_ref()
    }

    pub fn to_ir_module(&self) -> Result<Module, String> {
        if let Some(live) = &self.live {
            return Ok(live.ir.clone());
        }
        decode_wzlt_module(self.data())
    }

    pub fn to_ir_and_meta(&self) -> Result<(Module, WzModuleMeta), String> {
        if let Some(live) = &self.live {
            return Ok((live.ir.clone(), WzModuleMeta::from_module(live)));
        }
        decode_wzlt_bundle_full(self.data())
    }
}

impl ModuleBufferMethods for WzModuleBuffer {
    fn data(&self) -> &[u8] {
        self.wire.get_or_init(|| {
            let live = self
                .live
                .as_ref()
                .expect("WzModuleBuffer without wire bytes must hold a live module");
            encode_wzlt_bundle_full(live, self.is_thin)
                .expect("WZIR/WZLT serialization via libwhizzler_core should never fail")
        })
    }
}

/// Encodes a `wz_ir::Module` into a canonical `WZLT` v1 envelope via `libwhizzler_core`.
pub fn encode_wzlt_bundle(name: &str, ir: &Module, is_thin: bool) -> Result<Vec<u8>, String> {
    let cm_bytes = encode_wz_module_parts_wire(
        name,
        ir,
        &FxHashSet::default(),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &[],
        &[],
        None,
        false,
        false,
    )?;
    core_lib()?.encode_wzlt(&cm_bytes, is_thin)
}

/// Encodes a full [`WzModule`] (IR + side tables) into a `WZLT` v1 envelope via `libwhizzler_core`.
pub fn encode_wzlt_bundle_full(module: &WzModule, is_thin: bool) -> Result<Vec<u8>, String> {
    let cm_bytes = encode_wz_module_wire(module)?;
    core_lib()?.encode_wzlt(&cm_bytes, is_thin)
}

/// Decodes a `wz_ir::Module` from `WZLT` v1 or raw `WZIR` v2 bytes via `libwhizzler_core`.
pub fn decode_wzlt_module(bytes: &[u8]) -> Result<Module, String> {
    let raw_ir = core_lib()?.decode_wzlt(bytes, 2)?;
    decode_module(&raw_ir).map_err(|e| format!("WZIR decode failed: {e}"))
}

/// Decodes a `(Module, WzModuleMeta)` pair from `WZLT` v1 bytes via `libwhizzler_core`.
pub fn decode_wzlt_bundle_full(bytes: &[u8]) -> Result<(Module, WzModuleMeta), String> {
    let cm_bytes = core_lib()?.decode_wzlt(bytes, 0)?;
    let wz = decode_wz_module_wire(&cm_bytes)?;
    let meta = WzModuleMeta::from_module(&wz);
    Ok((wz.ir, meta))
}

/// Extracts [`ModuleSymbolSummary`] from a `WZLT` v1 envelope via `libwhizzler_core`.
pub fn decode_wzlt_summary(bytes: &[u8]) -> Result<ModuleSymbolSummary, String> {
    let json_bytes = core_lib()?.decode_wzlt(bytes, 1)?;
    let v: serde_json::Value = serde_json::from_slice(&json_bytes)
        .map_err(|e| format!("invalid WZLT summary JSON: {e}"))?;
    let vec_str = |k: &str| -> Vec<String> {
        v[k].as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_str().map(str::to_owned))
            .collect()
    };
    Ok(ModuleSymbolSummary {
        module_name: v["module_name"].as_str().unwrap_or("").to_owned(),
        defined_funcs: vec_str("defined_funcs"),
        extern_funcs: vec_str("extern_funcs"),
        defined_data: vec_str("defined_data"),
        used_symbols: vec_str("used_symbols"),
        nounwind_funcs: vec_str("nounwind_funcs"),
    })
}
