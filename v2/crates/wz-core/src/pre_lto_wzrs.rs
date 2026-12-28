//! `WZRS` v1 per-item owner-priority bit codec (`WZRS_FLAG_HAS_OWNER_PRIO`) and unit tests.

use wz_ir::DataSection;

/// `WZRS` v1 header flag indicating trailing per-item owner-priority tables
/// (`defined_funcs.len()` bytes followed by `defined_data.len()` bytes).
pub const WZRS_FLAG_HAS_OWNER_PRIO: u16 = 1 << 1;

/// Owner-priority bit: item has `Linkage::External`.
pub const WZRS_PRIO_IS_EXTERNAL: u8 = 1 << 0;
/// Owner-priority bit: function has non-empty blocks, or data has non-empty bytes/relocs.
pub const WZRS_PRIO_NON_EMPTY: u8 = 1 << 1;
/// Owner-priority bit: item is a function alias or data alias (triggers union fallback).
pub const WZRS_PRIO_IS_ALIAS: u8 = 1 << 2;

const WZRS_PRIO_VALID_MASK: u8 =
    WZRS_PRIO_IS_EXTERNAL | WZRS_PRIO_NON_EMPTY | WZRS_PRIO_IS_ALIAS;

/// Encodes `(is_external, non_empty, is_alias)` into a compact `u8` priority mask.
#[inline]
pub const fn pack_owner_prio(is_external: bool, non_empty: bool, is_alias: bool) -> u8 {
    let mut bits = 0u8;
    if is_external {
        bits |= WZRS_PRIO_IS_EXTERNAL;
    }
    if non_empty {
        bits |= WZRS_PRIO_NON_EMPTY;
    }
    if is_alias {
        bits |= WZRS_PRIO_IS_ALIAS;
    }
    bits
}

/// Decodes a packed owner-priority mask into `(is_external, non_empty, is_alias)`.
#[inline]
pub const fn unpack_owner_prio(bits: u8) -> (bool, bool, bool) {
    (
        (bits & WZRS_PRIO_IS_EXTERNAL) != 0,
        (bits & WZRS_PRIO_NON_EMPTY) != 0,
        (bits & WZRS_PRIO_IS_ALIAS) != 0,
    )
}

/// Returns `true` when `section` is an intrinsic linker/PGO root section matching `gc.rs`.
#[inline]
pub const fn is_intrinsic_root_data_section(section: DataSection) -> bool {
    matches!(
        section,
        DataSection::InitArray | DataSection::PgoCnt | DataSection::PgoMeta
    )
}

/// Returns `true` when `func_prios` and `data_prios` form a complete, non-empty owner-priority
/// table aligned with `(n_funcs, n_data)`.
#[inline]
pub fn has_complete_owner_prios(
    func_prios: &[u8],
    n_funcs: usize,
    data_prios: &[u8],
    n_data: usize,
) -> bool {
    func_prios.len() == n_funcs
        && data_prios.len() == n_data
        && (!func_prios.is_empty() || !data_prios.is_empty())
}

/// Appends the compact trailing `func_prios` and `data_prios` tables to `out`.
#[inline]
pub fn write_owner_prios(out: &mut Vec<u8>, func_prios: &[u8], data_prios: &[u8]) {
    out.extend_from_slice(func_prios);
    out.extend_from_slice(data_prios);
}

/// Reads and validates the trailing `(func_prios, data_prios)` tables from `bytes[*cursor..]`.
pub fn read_owner_prios(
    bytes: &[u8],
    cursor: &mut usize,
    n_funcs: usize,
    n_data: usize,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let total = n_funcs
        .checked_add(n_data)
        .ok_or_else(|| "WZRS owner-priority length overflow".to_owned())?;
    let end = cursor
        .checked_add(total)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| "truncated WZRS owner-priority table".to_owned())?;
    let slice = &bytes[*cursor..end];
    if let Some(&bad) = slice.iter().find(|&&b| (b & !WZRS_PRIO_VALID_MASK) != 0) {
        return Err(format!("invalid WZRS owner-priority bits 0x{bad:02x}"));
    }
    *cursor = end;
    Ok((slice[..n_funcs].to_vec(), slice[n_funcs..].to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::{CoreModule, decode_core_module_with_raw_wzir, encode_core_module};
    use crate::pre_lto::{
        WzModuleMeta, WzSymbolSummary, decode_wzlt_reach_summary, encode_wzlt_bundle_full,
        encode_wzlt_bundle_full_with_raw_wzir, encode_wzlt_bundle_with_meta,
    };
    use wz_ir::{GlobalRef, Linkage, TypeId, Visibility, builder::ModuleBuilder};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn wzrs_owner_prio_roundtrips_and_decodes_legacy_without_flag() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let ext_fn = mb.declare_function("ext_fn", vec![], vec![], CallingConv::Aapcs64);
        mb.module_mut().defined_func_mut(ext_fn).unwrap().meta.linkage = Linkage::External;
        {
            let mut b = mb.build_function(ext_fn);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.ret(&[]);
            b.finish();
        }
        let weak_empty = mb.declare_function("weak_empty", vec![], vec![], CallingConv::Aapcs64);
        mb.module_mut().defined_func_mut(weak_empty).unwrap().meta.linkage = Linkage::LinkOnceOdr;
        mb.add_alias("fn_alias", ext_fn, Linkage::External, Visibility::Default);

        let d_nonempty = mb.add_data("d_nonempty", 8, DataSection::Rodata, vec![1, 2, 3, 4]);
        mb.module_mut().data_objects[d_nonempty.index()].linkage = Linkage::External;
        let d_empty = mb.add_data("d_empty", 8, DataSection::Bss, Vec::new());
        mb.module_mut().data_objects[d_empty.index()].linkage = Linkage::LinkOnceOdr;

        let ir = mb.finish();
        let meta = WzModuleMeta::default();
        let summary = WzSymbolSummary::from_ir_and_meta(&ir, &meta);
        assert_eq!(summary.defined_funcs, ["ext_fn", "weak_empty", "fn_alias"]);
        assert_eq!(
            summary.func_prios,
            [
                pack_owner_prio(true, true, false),
                pack_owner_prio(false, false, false),
                pack_owner_prio(true, true, true),
            ]
        );
        assert_eq!(summary.defined_data, ["d_nonempty", "d_empty"]);
        assert_eq!(
            summary.data_prios,
            [
                pack_owner_prio(true, true, false),
                pack_owner_prio(false, false, false),
            ]
        );

        let encoded = summary.to_binary_bytes();
        let flags = u16::from_le_bytes([encoded[6], encoded[7]]);
        assert_ne!(flags & WZRS_FLAG_HAS_OWNER_PRIO, 0);
        let decoded = WzSymbolSummary::from_binary_bytes(&encoded).unwrap();
        assert_eq!(decoded, summary);

        // Direct WZLT encoding must emit identical ReachSummary.
        let wzlt = encode_wzlt_bundle_with_meta(&ir, &meta, false).unwrap();
        assert_eq!(decode_wzlt_reach_summary(&wzlt).unwrap(), summary);

        // Legacy summary without priority tables clears the flag and decodes cleanly.
        let mut legacy = summary.clone();
        legacy.func_prios.clear();
        legacy.data_prios.clear();
        let legacy_bytes = legacy.to_binary_bytes();
        let legacy_flags = u16::from_le_bytes([legacy_bytes[6], legacy_bytes[7]]);
        assert_eq!(legacy_flags & WZRS_FLAG_HAS_OWNER_PRIO, 0);
        let legacy_dec = WzSymbolSummary::from_binary_bytes(&legacy_bytes).unwrap();
        assert!(legacy_dec.func_prios.is_empty());
        assert!(legacy_dec.data_prios.is_empty());
        assert!(legacy_dec.func_prio(0).is_none());
        assert!(legacy_dec.data_prio(0).is_none());
    }

    #[test]
    fn wzrs_roots_init_array_pgo_cnt_and_pgo_meta_sections() {
        for section in [DataSection::InitArray, DataSection::PgoCnt, DataSection::PgoMeta] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
            let ctor = mb.declare_function("local_ctor", vec![], vec![], CallingConv::SysV64);
            mb.module_mut().defined_func_mut(ctor).unwrap().meta.linkage = Linkage::Internal;
            {
                let mut b = mb.build_function(ctor);
                let bb = b.create_block();
                b.switch_to_block(bb);
                b.ret(&[]);
                b.finish();
            }
            let local_slot = mb.add_data("local_sec_entry", 8, section, vec![0; 8]);
            mb.module_mut().data_objects[local_slot.index()].linkage = Linkage::Internal;
            mb.add_data_reloc(local_slot, 0, GlobalRef::Func(ctor), 0);

            let global_slot = mb.add_data("global_sec_entry", 8, section, vec![0; 8]);
            mb.module_mut().data_objects[global_slot.index()].linkage = Linkage::External;

            let ir = mb.finish();
            let summary = WzSymbolSummary::from_ir_and_meta(&ir, &WzModuleMeta::default());
            assert!(
                !summary.root_local_nodes.is_empty(),
                "{section:?}: local data in root section must be in root_local_nodes"
            );
            assert!(
                summary.root_link_section_syms.iter().any(|s| s == "global_sec_entry"),
                "{section:?}: global data in root section must be in root_link_section_syms"
            );
        }
    }

    #[test]
    fn raw_wzir_wzlt_encode_matches_full_encode_byte_for_byte() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let f = mb.declare_function("sample", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        mb.module_mut().defined_func_mut(f).unwrap().meta.linkage = Linkage::External;
        {
            let mut b = mb.build_function(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            b.ret(&[p0]);
            b.finish();
        }
        let cm = CoreModule::from_ir("sample_cgu".to_owned(), mb.finish());
        let wzcm = encode_core_module(&cm).unwrap();
        let (decoded, raw_wzir) = decode_core_module_with_raw_wzir(&wzcm).unwrap();
        for is_thin in [false, true] {
            let expected = encode_wzlt_bundle_full(&decoded, is_thin).unwrap();
            let reused = encode_wzlt_bundle_full_with_raw_wzir(&decoded, raw_wzir, is_thin).unwrap();
            assert_eq!(reused, expected, "is_thin={is_thin}");
        }
    }
}
