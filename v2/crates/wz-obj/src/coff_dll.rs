//! PE/COFF `.drectve` linker directive emission (`dllexport` `/EXPORT:` and `#[used]` `/INCLUDE:`)
//! plus deterministic CGU-unique external anchor generation for local `#[used]` symbols.

use object::SectionKind as ObjSectionKind;
use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::ObjectFormat;

use super::coff_bigobj::CoffBackend;
use crate::fold::PreparedModule;
use crate::model::{Linkage, ObjSymbolId, ObjectError, SymbolDecl, SymbolKind};

/// Maximum payload prefix bytes hashed per symbol when generating local `#[used]` anchor names.
const LOCAL_ANCHOR_PAYLOAD_PREFIX_BYTES: usize = 64;

struct LocalRetainedSpec<'a> {
    id: ObjSymbolId,
    linker_name: String,
    kind: SymbolKind,
    payload_len: u64,
    payload_prefix: &'a [u8],
}

/// Emits a single COFF `.drectve` section combining:
/// 1. `/INCLUDE:` directives for all `retained_symbols` (synthesizing deterministic,
///    CGU-unique external anchor symbols at the exact `(section, offset)` of every
///    `Linkage::Local` retained symbol so MSVC `link.exe /OPT:REF` keeps its section), and
/// 2. `/EXPORT:` (or `/EXPORT:<name>,DATA`) directives for all `dllexport_symbols`.
pub(super) fn emit_coff_directives<B: CoffBackend>(
    module: &PreparedModule<'_>,
    backend: &mut B,
    sym_map: &FxHashMap<ObjSymbolId, B::SymId>,
    section_ids: &mut FxHashSet<B::SecId>,
) -> Result<(), ObjectError> {
    if module.retained_symbols.is_empty() && module.dllexport_symbols.is_empty() {
        return Ok(());
    }

    let retained_ids: FxHashSet<ObjSymbolId> = module.retained_symbols.iter().copied().collect();
    let dllexport_ids: FxHashSet<ObjSymbolId> = module.dllexport_symbols.iter().copied().collect();

    let mut include_names: Vec<String> = Vec::new();
    let mut local_retained: Vec<LocalRetainedSpec<'_>> = Vec::new();
    let mut exports: Vec<(String, bool)> = Vec::new();

    // Build payload lookup maps only if aliases exist and are retained locally.
    let need_fn_alias_targets = module
        .function_aliases
        .iter()
        .any(|a| retained_ids.contains(&a.symbol.id) && a.symbol.linkage == Linkage::Local);
    let fn_payload_by_id: FxHashMap<ObjSymbolId, (u64, &[u8])> = if need_fn_alias_targets {
        module
            .functions
            .iter()
            .map(|f| {
                let prefix_len = f.bytes.len().min(LOCAL_ANCHOR_PAYLOAD_PREFIX_BYTES);
                (f.symbol.id, (f.bytes.len() as u64, &f.bytes[..prefix_len]))
            })
            .collect()
    } else {
        FxHashMap::default()
    };

    let need_data_alias_targets = module
        .data_aliases
        .iter()
        .any(|a| retained_ids.contains(&a.symbol.id) && a.symbol.linkage == Linkage::Local);
    let data_payload_by_id: FxHashMap<ObjSymbolId, (u64, &[u8])> = if need_data_alias_targets {
        module
            .data
            .iter()
            .map(|d| {
                let len = if d.section.is_bss() {
                    d.zero_fill_len
                } else {
                    d.bytes.len() as u64
                };
                let prefix_len = d.bytes.len().min(LOCAL_ANCHOR_PAYLOAD_PREFIX_BYTES);
                (d.symbol.id, (len, &d.bytes[..prefix_len]))
            })
            .collect()
    } else {
        FxHashMap::default()
    };

    for f in module.functions.iter() {
        let prefix_len = f.bytes.len().min(LOCAL_ANCHOR_PAYLOAD_PREFIX_BYTES);
        collect_symbol_directives(
            &f.symbol,
            f.bytes.len() as u64,
            &f.bytes[..prefix_len],
            &retained_ids,
            &dllexport_ids,
            &mut include_names,
            &mut local_retained,
            &mut exports,
        )?;
    }
    for a in module.function_aliases.iter() {
        let (len, prefix) = fn_payload_by_id.get(&a.target).copied().unwrap_or((0, &[]));
        collect_symbol_directives(
            &a.symbol,
            len,
            prefix,
            &retained_ids,
            &dllexport_ids,
            &mut include_names,
            &mut local_retained,
            &mut exports,
        )?;
    }
    for d in module.data.iter() {
        let len = if d.section.is_bss() {
            d.zero_fill_len
        } else {
            d.bytes.len() as u64
        };
        let prefix_len = d.bytes.len().min(LOCAL_ANCHOR_PAYLOAD_PREFIX_BYTES);
        collect_symbol_directives(
            &d.symbol,
            len,
            &d.bytes[..prefix_len],
            &retained_ids,
            &dllexport_ids,
            &mut include_names,
            &mut local_retained,
            &mut exports,
        )?;
    }
    for a in module.data_aliases.iter() {
        let (len, prefix) = data_payload_by_id.get(&a.target).copied().unwrap_or((0, &[]));
        collect_symbol_directives(
            &a.symbol,
            len,
            prefix,
            &retained_ids,
            &dllexport_ids,
            &mut include_names,
            &mut local_retained,
            &mut exports,
        )?;
    }

    if !local_retained.is_empty() {
        local_retained.sort_by(|a, b| a.linker_name.cmp(&b.linker_name).then_with(|| a.id.cmp(&b.id)));
        let module_fp = compute_module_used_fingerprint(module);
        let mut reserved_anchors = collect_existing_anchor_names(module);

        for (idx, spec) in local_retained.iter().enumerate() {
            let orig_sym = *sym_map.get(&spec.id).ok_or_else(|| {
                ObjectError::EmitError(format!(
                    "missing emitted COFF symbol for local retained {:?}",
                    spec.id
                ))
            })?;
            let (sec_id, offset, size) =
                backend.symbol_section_and_offset(orig_sym).ok_or_else(|| {
                    ObjectError::EmitError(format!(
                        "local retained COFF symbol {:?} (`{}`) is not defined in a section",
                        spec.id, spec.linker_name
                    ))
                })?;

            let anchor_name = synthesize_local_used_anchor_name(
                &module_fp,
                idx,
                spec,
                &mut reserved_anchors,
            );
            backend.add_external_anchor(
                anchor_name.as_bytes().to_vec(),
                spec.kind,
                sec_id,
                offset,
                size,
            );
            include_names.push(anchor_name);
        }
    }

    if include_names.is_empty() && exports.is_empty() {
        return Ok(());
    }

    include_names.sort();
    include_names.dedup();
    exports.sort();
    exports.dedup();

    let mut directives = Vec::new();
    for name in include_names {
        directives.extend_from_slice(b" /INCLUDE:");
        append_coff_directive_arg(&mut directives, &name);
    }
    for (name, is_data) in exports {
        directives.extend_from_slice(b" /EXPORT:");
        append_coff_directive_arg(&mut directives, &name);
        if is_data {
            directives.extend_from_slice(b",DATA");
        }
    }

    let sec_id = backend.add_section(b".drectve".to_vec(), ObjSectionKind::Linker);
    section_ids.insert(sec_id);
    backend.append_section_data(sec_id, &directives, 1);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_symbol_directives<'a>(
    decl: &SymbolDecl,
    payload_len: u64,
    payload_prefix: &'a [u8],
    retained_ids: &FxHashSet<ObjSymbolId>,
    dllexport_ids: &FxHashSet<ObjSymbolId>,
    include_names: &mut Vec<String>,
    local_retained: &mut Vec<LocalRetainedSpec<'a>>,
    exports: &mut Vec<(String, bool)>,
) -> Result<(), ObjectError> {
    let is_retained = retained_ids.contains(&decl.id);
    let is_dllexport = dllexport_ids.contains(&decl.id);
    if !is_retained && !is_dllexport {
        return Ok(());
    }

    let name = decl.linker_name(ObjectFormat::Coff);
    if is_retained {
        validate_directive_symbol_name(&name, "retained")?;
        if decl.linkage == Linkage::Local {
            local_retained.push(LocalRetainedSpec {
                id: decl.id,
                linker_name: name.clone(),
                kind: decl.kind,
                payload_len,
                payload_prefix,
            });
        } else {
            include_names.push(name.clone());
        }
    }
    if is_dllexport {
        validate_directive_symbol_name(&name, "dllexport")?;
        let is_data = decl.kind != SymbolKind::Function;
        exports.push((name, is_data));
    }
    Ok(())
}

fn validate_directive_symbol_name(name: &str, role: &str) -> Result<(), ObjectError> {
    if name.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)) {
        return Err(ObjectError::EmitError(format!(
            "COFF {role} symbol `{name}` contains control characters forbidden in `.drectve`"
        )));
    }
    Ok(())
}

fn compute_module_used_fingerprint(module: &PreparedModule<'_>) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"wz-obj-coff-local-used-v1\0");

    let hash_str = |h: &mut blake3::Hasher, s: &str| {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    };

    hasher.update(&(module.functions.len() as u64).to_le_bytes());
    for f in module.functions.iter() {
        let name = f.symbol.linker_name(ObjectFormat::Coff);
        hash_str(&mut hasher, &name);
        hasher.update(&[u8::from(f.symbol.linkage == Linkage::Local)]);
        hasher.update(&(f.bytes.len() as u64).to_le_bytes());
        let prefix_len = f.bytes.len().min(LOCAL_ANCHOR_PAYLOAD_PREFIX_BYTES);
        hasher.update(&f.bytes[..prefix_len]);
    }

    hasher.update(&(module.function_aliases.len() as u64).to_le_bytes());
    for a in module.function_aliases.iter() {
        let name = a.symbol.linker_name(ObjectFormat::Coff);
        hash_str(&mut hasher, &name);
    }

    hasher.update(&(module.data.len() as u64).to_le_bytes());
    for d in module.data.iter() {
        let name = d.symbol.linker_name(ObjectFormat::Coff);
        hash_str(&mut hasher, &name);
        hasher.update(&[u8::from(d.symbol.linkage == Linkage::Local), d.section.canonical_rank()]);
        hasher.update(&d.zero_fill_len.to_le_bytes());
        hasher.update(&(d.bytes.len() as u64).to_le_bytes());
        let prefix_len = d.bytes.len().min(LOCAL_ANCHOR_PAYLOAD_PREFIX_BYTES);
        hasher.update(&d.bytes[..prefix_len]);
    }

    hasher.update(&(module.data_aliases.len() as u64).to_le_bytes());
    for a in module.data_aliases.iter() {
        let name = a.symbol.linker_name(ObjectFormat::Coff);
        hash_str(&mut hasher, &name);
    }

    hasher.update(&(module.extern_symbols.len() as u64).to_le_bytes());
    for e in module.extern_symbols.iter() {
        let name = e.linker_name(ObjectFormat::Coff);
        hash_str(&mut hasher, &name);
    }

    *hasher.finalize().as_bytes()
}

fn collect_existing_anchor_names(module: &PreparedModule<'_>) -> FxHashSet<String> {
    let mut existing = FxHashSet::default();
    let mut check = |decl: &SymbolDecl| {
        let name = decl.linker_name(ObjectFormat::Coff);
        if name.starts_with("__wz_used_") {
            existing.insert(name);
        }
    };
    for f in module.functions.iter() {
        check(&f.symbol);
    }
    for a in module.function_aliases.iter() {
        check(&a.symbol);
    }
    for d in module.data.iter() {
        check(&d.symbol);
    }
    for a in module.data_aliases.iter() {
        check(&a.symbol);
    }
    for e in module.extern_symbols.iter() {
        check(e);
    }
    existing
}

fn synthesize_local_used_anchor_name(
    module_fp: &[u8; 32],
    idx: usize,
    spec: &LocalRetainedSpec<'_>,
    reserved_anchors: &mut FxHashSet<String>,
) -> String {
    let kind_tag = match spec.kind {
        SymbolKind::Function => 1u8,
        SymbolKind::Data => 2u8,
        SymbolKind::Tls => 3u8,
    };
    let mut nonce = 0u64;
    loop {
        let mut h = blake3::Hasher::new();
        h.update(module_fp);
        h.update(&(idx as u64).to_le_bytes());
        h.update(&nonce.to_le_bytes());
        h.update(&[kind_tag]);
        h.update(&(spec.linker_name.len() as u64).to_le_bytes());
        h.update(spec.linker_name.as_bytes());
        h.update(&spec.payload_len.to_le_bytes());
        h.update(&(spec.payload_prefix.len() as u64).to_le_bytes());
        h.update(spec.payload_prefix);
        let digest = h.finalize();
        let mut lo = [0u8; 8];
        lo.copy_from_slice(&digest.as_bytes()[..8]);
        let hash64 = u64::from_le_bytes(lo);
        let candidate = format!("__wz_used_{hash64:016x}_{idx}");
        if reserved_anchors.insert(candidate.clone()) {
            return candidate;
        }
        nonce += 1;
    }
}

/// Appends `arg` to a COFF `.drectve` command line using Win32 quoting rules so spaces,
/// quotes, and trailing backslashes cannot break or inject linker directives.
pub(super) fn append_coff_directive_arg(out: &mut Vec<u8>, arg: &str) {
    if !arg.bytes().any(|b| b.is_ascii_whitespace() || b == b'"') {
        out.extend_from_slice(arg.as_bytes());
        return;
    }
    out.push(b'"');
    let mut backslashes = 0usize;
    for b in arg.bytes() {
        match b {
            b'\\' => backslashes += 1,
            b'"' => {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push(b'\\');
                }
                out.push(b'"');
                backslashes = 0;
            }
            other => {
                for _ in 0..backslashes {
                    out.push(b'\\');
                }
                backslashes = 0;
                out.push(other);
            }
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push(b'\\');
    }
    out.push(b'"');
}
