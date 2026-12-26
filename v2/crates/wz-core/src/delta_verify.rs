//! Pure delta-patch verification backed by `wz-patcher` (`BaseBinarySymbols`,
//! `verify_patchable_symbols`, and slack-capacity bounds).

use std::collections::HashSet;

use rustc_hash::FxHashSet;
use wz_ir::{DataId, FuncEntry, Linkage, Module};
use wz_patcher::{BaseBinarySymbols, SymbolVerifyReport, verify_patchable_symbols};
use wz_target::Arch;

/// Pure verification outcome returned across `libwhizzler_core`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreDeltaVerifyResult {
    Patchable(SymbolVerifyReport),
    NoDirtyFunctions,
    BaseBinaryUnreadable(String),
    SymbolNotPatchable(SymbolVerifyReport),
}

fn align_up(offset: usize, align: usize) -> usize {
    let a = align.max(1);
    let rem = offset % a;
    if rem == 0 {
        offset
    } else {
        offset.saturating_add(a - rem)
    }
}

fn is_implicit_extern_data(d: &wz_ir::DataObject) -> bool {
    d.bytes.is_empty()
        && d.relocs.is_empty()
        && d.linkage == Linkage::External
        && !d.name.is_empty()
}

fn collect_module_externs<'a>(
    module: &'a Module,
    explicit_extern_data: Option<&FxHashSet<DataId>>,
) -> Vec<&'a str> {
    let mut externs: Vec<&'a str> = Vec::with_capacity(module.extern_funcs.len());
    let mut seen: HashSet<&'a str> = HashSet::new();

    for entry in &module.func_index {
        if let FuncEntry::Extern(ei) = *entry {
            let name = module.extern_funcs[ei as usize].name.as_str();
            if !name.is_empty() && seen.insert(name) {
                externs.push(name);
            }
        }
    }

    for d in &module.data_objects {
        let is_ext = match explicit_extern_data {
            Some(set) => set.contains(&d.id),
            None => is_implicit_extern_data(d),
        };
        if is_ext && !d.name.is_empty() && seen.insert(d.name.as_str()) {
            externs.push(d.name.as_str());
        }
    }

    externs
}

fn estimate_module_slack_footprint(
    module: &Module,
    explicit_extern_data: Option<&FxHashSet<DataId>>,
) -> usize {
    let fn_align = match module.target.arch {
        Arch::AArch64 => 4usize,
        Arch::X86_64 => 16usize,
        Arch::Wasm32 => 1usize,
    };
    let mut total = 0usize;

    for func in &module.functions {
        total = align_up(total, fn_align);
        let est_code = func.insts.len().max(1).saturating_mul(4);
        total = total.saturating_add(est_code);
    }

    for d in &module.data_objects {
        let is_ext = match explicit_extern_data {
            Some(set) => set.contains(&d.id),
            None => is_implicit_extern_data(d),
        };
        if is_ext {
            continue;
        }
        let align = usize::try_from(d.align.max(1))
            .unwrap_or(1)
            .next_power_of_two()
            .min(4096);
        total = align_up(total, align);
        total = total.saturating_add(d.bytes.len());
    }

    total
}

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let end = off.checked_add(2)?;
    let s = b.get(off..end)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let s = b.get(off..end)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let s = b.get(off..end)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Computes the aligned allocatable code/data byte footprint of an emitted ELF64,
/// Mach-O 64, or COFF object file using strictly checked arithmetic.
pub fn emitted_object_alloc_footprint(obj_bytes: &[u8]) -> Option<usize> {
    if obj_bytes.len() >= 64
        && obj_bytes.get(0..4) == Some(b"\x7fELF".as_slice())
        && obj_bytes.get(4) == Some(&2)
        && obj_bytes.get(5) == Some(&1)
    {
        const SHF_ALLOC: u64 = 0x2;
        let e_shoff = usize::try_from(read_u64_le(obj_bytes, 40)?).ok()?;
        let e_shentsize = usize::from(read_u16_le(obj_bytes, 58)?);
        let e_shnum = usize::from(read_u16_le(obj_bytes, 60)?);
        if e_shentsize < 64 {
            return None;
        }
        let table_end = e_shnum
            .checked_mul(e_shentsize)
            .and_then(|n| e_shoff.checked_add(n))?;
        if table_end > obj_bytes.len() {
            return None;
        }
        let mut total = 0usize;
        for i in 0..e_shnum {
            let hdr_off = i.checked_mul(e_shentsize)?.checked_add(e_shoff)?;
            let hdr = obj_bytes.get(hdr_off..hdr_off.checked_add(64)?)?;
            let sh_flags = read_u64_le(hdr, 8)?;
            if (sh_flags & SHF_ALLOC) != 0 {
                let sh_size = usize::try_from(read_u64_le(hdr, 32)?).ok()?;
                let sh_align = usize::try_from(read_u64_le(hdr, 48)?)
                    .ok()
                    .unwrap_or(1)
                    .clamp(1, 4096);
                total = align_up(total, sh_align).saturating_add(sh_size);
            }
        }
        return Some(total);
    }

    if obj_bytes.len() >= 32 && obj_bytes.get(0..4) == Some(0xFEED_FACFu32.to_le_bytes().as_slice())
    {
        const LC_SEGMENT_64: u32 = 0x19;
        let ncmds = usize::try_from(read_u32_le(obj_bytes, 16)?).ok()?;
        let max_cmds = obj_bytes.len().saturating_sub(32) / 8;
        if ncmds > max_cmds {
            return None;
        }
        let mut off = 32usize;
        let mut total = 0usize;
        for _ in 0..ncmds {
            let lc_hdr = obj_bytes.get(off..off.checked_add(8)?)?;
            let cmd = read_u32_le(lc_hdr, 0)?;
            let cmdsize = usize::try_from(read_u32_le(lc_hdr, 4)?).ok()?;
            if cmdsize < 8 {
                return None;
            }
            let lc_end = off.checked_add(cmdsize)?;
            let lc = obj_bytes.get(off..lc_end)?;
            if cmd == LC_SEGMENT_64 && lc.len() >= 72 {
                let nsects = usize::try_from(read_u32_le(lc, 64)?).ok()?;
                let max_sects = lc.len().saturating_sub(72) / 80;
                if nsects > max_sects {
                    return None;
                }
                let mut soff = 72usize;
                for _ in 0..nsects {
                    let send = soff.checked_add(80)?;
                    let sect = lc.get(soff..send)?;
                    let segname = sect.get(16..32)?;
                    if !segname.starts_with(b"__DWARF") {
                        let size = usize::try_from(read_u64_le(sect, 40)?).ok()?;
                        let align_pow2 = read_u32_le(sect, 52)?.min(12);
                        let align = 1usize << align_pow2;
                        total = align_up(total, align).saturating_add(size);
                    }
                    soff = send;
                }
            }
            off = lc_end;
        }
        return Some(total);
    }

    if obj_bytes.len() >= 20 {
        let machine = read_u16_le(obj_bytes, 0)?;
        if machine == 0x8664 || machine == 0xAA64 {
            const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
            const IMAGE_SCN_LNK_INFO: u32 = 0x0000_0200;
            let nsects = usize::from(read_u16_le(obj_bytes, 2)?);
            let opt_hdr_size = usize::from(read_u16_le(obj_bytes, 16)?);
            let mut off = 20usize.checked_add(opt_hdr_size)?;
            let mut total = 0usize;
            for _ in 0..nsects {
                let end = off.checked_add(40)?;
                let sect = obj_bytes.get(off..end)?;
                let chars = read_u32_le(sect, 36)?;
                if (chars & (IMAGE_SCN_MEM_DISCARDABLE | IMAGE_SCN_LNK_INFO)) == 0 {
                    let vsize = usize::try_from(read_u32_le(sect, 8)?).ok()?;
                    let raw_sz = usize::try_from(read_u32_le(sect, 16)?).ok()?;
                    total = align_up(total, 16).saturating_add(vsize.max(raw_sz));
                }
                off = end;
            }
            return Some(total);
        }
    }

    None
}

/// Verifies a delta `wz_ir::Module` (and optional `extern_data` set) against raw base binary bytes.
pub fn verify_delta_module_against_bytes(
    module: &Module,
    explicit_extern_data: Option<&FxHashSet<DataId>>,
    base_bytes: &[u8],
) -> CoreDeltaVerifyResult {
    let base = match BaseBinarySymbols::from_bytes(base_bytes.to_vec()) {
        Ok(b) => b,
        Err(e) => return CoreDeltaVerifyResult::BaseBinaryUnreadable(e.to_string()),
    };

    let mut dirty_names: Vec<&str> = Vec::with_capacity(module.functions.len());
    for entry in &module.func_index {
        if let FuncEntry::Defined(fi) = *entry {
            dirty_names.push(module.functions[fi as usize].name.as_str());
        }
    }
    if dirty_names.is_empty() {
        return CoreDeltaVerifyResult::NoDirtyFunctions;
    }

    let extern_names = collect_module_externs(module, explicit_extern_data);
    let mut report = verify_patchable_symbols(
        &base,
        &dirty_names,
        &extern_names,
        base.min_trampoline_bytes(),
    );

    if base.arch() != module.target.arch {
        report.unpatchable.push((
            "<delta-module>".to_string(),
            format!(
                "base binary architecture {:?} does not match delta target architecture {:?}",
                base.arch(),
                module.target.arch
            ),
        ));
    }

    let est_footprint = estimate_module_slack_footprint(module, explicit_extern_data);
    if report.has_slack_segment && est_footprint > report.slack_capacity {
        report.unpatchable.push((
            "<delta-module>".to_string(),
            format!(
                "estimated code/data footprint ({est_footprint}B) exceeds slack capacity ({}B)",
                report.slack_capacity
            ),
        ));
    }

    if !report.is_patchable() {
        return CoreDeltaVerifyResult::SymbolNotPatchable(report);
    }
    CoreDeltaVerifyResult::Patchable(report)
}

/// Verifies an emitted delta object's allocatable footprint against `base_bytes`'s slack capacity.
pub fn verify_emitted_delta_fits_slack_bytes(
    obj_bytes: &[u8],
    base_bytes: &[u8],
    report: &mut SymbolVerifyReport,
) -> Result<(), String> {
    let base = BaseBinarySymbols::from_bytes(base_bytes.to_vec()).map_err(|e| e.to_string())?;
    let footprint = emitted_object_alloc_footprint(obj_bytes).unwrap_or(obj_bytes.len());
    if base.has_slack_segment() && footprint > base.slack_capacity() {
        report.unpatchable.push((
            "<delta-object>".to_string(),
            format!(
                "emitted code/data footprint ({footprint}B) exceeds slack capacity ({}B)",
                base.slack_capacity()
            ),
        ));
    }
    Ok(())
}

/// Serializes [`CoreDeltaVerifyResult`] into a compact JSON string for C ABI return.
pub fn serialize_delta_verify_json(res: &CoreDeltaVerifyResult) -> String {
    fn report_json(r: &SymbolVerifyReport) -> serde_json::Value {
        serde_json::json!({
            "has_slack_segment": r.has_slack_segment,
            "slack_capacity": r.slack_capacity,
            "present": r.present,
            "missing": r.missing,
            "unpatchable": r.unpatchable,
            "unresolved_externs": r.unresolved_externs,
        })
    }
    let val = match res {
        CoreDeltaVerifyResult::Patchable(r) => serde_json::json!({
            "status": "patchable",
            "report": report_json(r),
        }),
        CoreDeltaVerifyResult::NoDirtyFunctions => serde_json::json!({
            "status": "no_dirty_functions",
        }),
        CoreDeltaVerifyResult::BaseBinaryUnreadable(msg) => serde_json::json!({
            "status": "base_binary_unreadable",
            "error": msg,
        }),
        CoreDeltaVerifyResult::SymbolNotPatchable(r) => serde_json::json!({
            "status": "symbol_not_patchable",
            "report": report_json(r),
        }),
    };
    val.to_string()
}
