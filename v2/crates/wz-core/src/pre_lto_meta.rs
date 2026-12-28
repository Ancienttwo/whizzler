//! Binary `WZTM` v1 (`TargetMeta`) encoder and decoder extracted from `pre_lto.rs`.

use rustc_hash::FxHashSet;
use wz_ir::{DataId, FuncId, Linkage, Module, Visibility};

use super::{
    BinReader, WZTM_FLAG_DLLEXPORT_ALIASES, WZTM_FLAG_DLL_STORAGE, WZTM_FLAG_THIN_LTO,
    WZTM_HEADER_SIZE, WZTM_MAGIC, WZTM_VERSION_1, WzModuleMeta, WzModuleMetaRef, write_bin_str,
    write_u32_list,
};

pub(super) fn linkage_to_tag(linkage: Linkage) -> u8 {
    match linkage {
        Linkage::External => 0,
        Linkage::Internal => 1,
        Linkage::Private => 2,
        Linkage::WeakOdr => 3,
        Linkage::LinkOnceOdr => 4,
        Linkage::WeakAny => 5,
        Linkage::LinkOnceAny => 6,
        Linkage::AvailableExternally => 7,
        Linkage::Common => 8,
    }
}

pub(super) fn linkage_from_tag(tag: u64) -> Option<Linkage> {
    match tag {
        0 => Some(Linkage::External),
        1 => Some(Linkage::Internal),
        2 => Some(Linkage::Private),
        3 => Some(Linkage::WeakOdr),
        4 => Some(Linkage::LinkOnceOdr),
        5 => Some(Linkage::WeakAny),
        6 => Some(Linkage::LinkOnceAny),
        7 => Some(Linkage::AvailableExternally),
        8 => Some(Linkage::Common),
        _ => None,
    }
}

pub(super) fn visibility_to_tag(vis: Visibility) -> u8 {
    match vis {
        Visibility::Default => 0,
        Visibility::Hidden => 1,
        Visibility::Protected => 2,
    }
}

pub(super) fn visibility_from_tag(tag: u64) -> Option<Visibility> {
    match tag {
        0 => Some(Visibility::Default),
        1 => Some(Visibility::Hidden),
        2 => Some(Visibility::Protected),
        _ => None,
    }
}

fn write_sorted_u32_str_pairs<'a>(
    out: &mut Vec<u8>,
    len: usize,
    iter: impl Iterator<Item = (u32, &'a str)>,
) {
    match len {
        0 => out.extend_from_slice(&0u32.to_le_bytes()),
        1 => {
            let mut it = iter;
            if let Some((k, s)) = it.next() {
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&k.to_le_bytes());
                write_bin_str(out, s);
            }
        }
        n => {
            let mut pairs: Vec<(u32, &str)> = Vec::with_capacity(n);
            pairs.extend(iter);
            pairs.sort_unstable();
            out.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
            for (k, s) in pairs {
                out.extend_from_slice(&k.to_le_bytes());
                write_bin_str(out, s);
            }
        }
    }
}

fn write_sorted_u32_set(out: &mut Vec<u8>, len: usize, mut iter: impl Iterator<Item = u32>) {
    match len {
        0 => out.extend_from_slice(&0u32.to_le_bytes()),
        1 => {
            if let Some(id) = iter.next() {
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&id.to_le_bytes());
            } else {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        n => {
            let mut ids: Vec<u32> = Vec::with_capacity(n);
            ids.extend(iter);
            ids.sort_unstable();
            write_u32_list(out, &ids);
        }
    }
}

/// Streams compact deterministic binary `WZTM` v1 `TargetMeta` directly into `out`.
pub(super) fn encode_target_meta_binary(
    meta: &WzModuleMetaRef<'_>,
    is_thin: bool,
    out: &mut Vec<u8>,
) {
    let has_dll = !meta.dllimport_funcs.is_empty()
        || !meta.dllimport_data.is_empty()
        || !meta.dllexport_funcs.is_empty()
        || !meta.dllexport_data.is_empty();
    let has_exp_aliases = !meta.dllexport_func_aliases.is_empty();
    let mut flags = if is_thin { WZTM_FLAG_THIN_LTO } else { 0 };
    if has_dll {
        flags |= WZTM_FLAG_DLL_STORAGE;
    }
    if has_exp_aliases {
        flags |= WZTM_FLAG_DLLEXPORT_ALIASES;
    }
    out.extend_from_slice(&WZTM_MAGIC);
    out.extend_from_slice(&WZTM_VERSION_1.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    write_bin_str(out, meta.module_name);

    write_sorted_u32_set(
        out,
        meta.extern_data.len(),
        meta.extern_data.iter().map(|d| d.raw()),
    );
    write_sorted_u32_str_pairs(
        out,
        meta.fn_link_sections.len(),
        meta.fn_link_sections
            .iter()
            .map(|(f, s)| (f.raw(), s.as_str())),
    );
    write_sorted_u32_str_pairs(
        out,
        meta.data_link_sections.len(),
        meta.data_link_sections
            .iter()
            .map(|(d, s)| (d.raw(), s.as_str())),
    );
    match meta.fn_aligns.len() {
        0 => out.extend_from_slice(&0u32.to_le_bytes()),
        1 => {
            let (f, a) = meta.fn_aligns.iter().next().unwrap();
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&f.raw().to_le_bytes());
            out.extend_from_slice(&a.to_le_bytes());
        }
        n => {
            let mut aligns: Vec<(u32, u32)> = Vec::with_capacity(n);
            aligns.extend(meta.fn_aligns.iter().map(|(f, &a)| (f.raw(), a)));
            aligns.sort_unstable();
            out.extend_from_slice(&(aligns.len() as u32).to_le_bytes());
            for (raw, a) in aligns {
                out.extend_from_slice(&raw.to_le_bytes());
                out.extend_from_slice(&a.to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&(meta.data_aliases.len() as u32).to_le_bytes());
    for &(a, t, l, v) in meta.data_aliases {
        out.extend_from_slice(&a.raw().to_le_bytes());
        out.extend_from_slice(&t.raw().to_le_bytes());
        out.push(linkage_to_tag(l));
        out.push(visibility_to_tag(v));
    }
    out.extend_from_slice(&(meta.used_symbols.len() as u32).to_le_bytes());
    for s in meta.used_symbols {
        write_bin_str(out, s);
    }
    if has_dll {
        write_sorted_u32_set(
            out,
            meta.dllimport_funcs.len(),
            meta.dllimport_funcs.iter().map(|f| f.raw()),
        );
        write_sorted_u32_set(
            out,
            meta.dllimport_data.len(),
            meta.dllimport_data.iter().map(|d| d.raw()),
        );
        write_sorted_u32_set(
            out,
            meta.dllexport_funcs.len(),
            meta.dllexport_funcs.iter().map(|f| f.raw()),
        );
        write_sorted_u32_set(
            out,
            meta.dllexport_data.len(),
            meta.dllexport_data.iter().map(|d| d.raw()),
        );
    }
    if has_exp_aliases {
        let mut names: Vec<&str> = meta
            .dllexport_func_aliases
            .iter()
            .map(String::as_str)
            .collect();
        names.sort_unstable();
        out.extend_from_slice(&(names.len() as u32).to_le_bytes());
        for s in names {
            write_bin_str(out, s);
        }
    }
}

/// Strictly bounds-checked decoder for binary `WZTM` v1 `TargetMeta` records.
pub(super) fn decode_target_meta_binary(
    bytes: &[u8],
    ir: &Module,
    meta: &mut WzModuleMeta,
) -> Result<(), String> {
    if bytes.len() < WZTM_HEADER_SIZE || bytes[0..4] != WZTM_MAGIC {
        return Err("invalid WZTM header".to_owned());
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != WZTM_VERSION_1 {
        return Err(format!("unsupported WZTM version {version}"));
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let mut r = BinReader::new(bytes, WZTM_HEADER_SIZE, "WZTM");
    meta.module_name = r.read_str()?.to_owned();
    let n_ext = r.read_count(4)?;
    meta.extern_data.reserve(n_ext);
    for _ in 0..n_ext {
        let did = DataId::new(r.read_u32()?);
        if did.index() < ir.data_objects.len() {
            meta.extern_data.insert(did);
        }
    }
    let n_fn_sec = r.read_count(8)?;
    meta.fn_link_sections.reserve(n_fn_sec);
    for _ in 0..n_fn_sec {
        let (fid, sec) = (FuncId::new(r.read_u32()?), r.read_str()?);
        if fid.index() < ir.func_index.len() {
            meta.fn_link_sections.insert(fid, sec.to_owned());
        }
    }
    let n_data_sec = r.read_count(8)?;
    meta.data_link_sections.reserve(n_data_sec);
    for _ in 0..n_data_sec {
        let (did, sec) = (DataId::new(r.read_u32()?), r.read_str()?);
        if did.index() < ir.data_objects.len() {
            meta.data_link_sections.insert(did, sec.to_owned());
        }
    }
    let n_align = r.read_count(8)?;
    meta.fn_aligns.reserve(n_align);
    for _ in 0..n_align {
        let (fid, align) = (FuncId::new(r.read_u32()?), r.read_u32()?);
        if fid.index() < ir.func_index.len() {
            meta.fn_aligns.insert(fid, align);
        }
    }
    let n_alias = r.read_count(10)?;
    meta.data_aliases.reserve(n_alias);
    for _ in 0..n_alias {
        let (ad, td) = (DataId::new(r.read_u32()?), DataId::new(r.read_u32()?));
        let l = linkage_from_tag(u64::from(r.read_u8()?));
        let v = visibility_from_tag(u64::from(r.read_u8()?));
        if let (Some(l), Some(v)) = (l, v)
            && ad.index() < ir.data_objects.len()
            && td.index() < ir.data_objects.len()
        {
            meta.data_aliases.push((ad, td, l, v));
        }
    }
    meta.used_symbols = r.read_str_list()?;
    if (flags & WZTM_FLAG_DLL_STORAGE) != 0 {
        for raw in r.read_u32_list()? {
            let fid = FuncId::new(raw);
            if fid.index() < ir.func_index.len() {
                meta.dllimport_funcs.insert(fid);
            }
        }
        for raw in r.read_u32_list()? {
            let did = DataId::new(raw);
            if did.index() < ir.data_objects.len() {
                meta.dllimport_data.insert(did);
            }
        }
        for raw in r.read_u32_list()? {
            let fid = FuncId::new(raw);
            if fid.index() < ir.func_index.len() {
                meta.dllexport_funcs.insert(fid);
            }
        }
        for raw in r.read_u32_list()? {
            let did = DataId::new(raw);
            if did.index() < ir.data_objects.len() {
                meta.dllexport_data.insert(did);
            }
        }
    }
    if (flags & WZTM_FLAG_DLLEXPORT_ALIASES) != 0 {
        let valid_aliases: FxHashSet<&str> = ir.aliases.iter().map(|a| a.name.as_str()).collect();
        for name in r.read_str_list()? {
            if valid_aliases.contains(name.as_str()) {
                meta.dllexport_func_aliases.insert(name);
            }
        }
    }
    r.finish()
}
