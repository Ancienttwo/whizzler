//! Extended CodeView (C13) helpers: DWARF-to-CodeView register remapping,
//! `S_FRAMEPROC`, `S_CONSTANT`, `> 64 KiB` live-range splitting, `LF_INDEX`
//! `LF_FIELDLIST` chaining, cyclic struct forward-declaration analysis,
//! `LF_PROCEDURE` signature reuse, and `DEBUG_S_LINES` column tables.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::Arch;

use super::{
    CV_LINE_FLAG_STATEMENT, CvReloc, CvRelocKind, CvTypeStream, DEBUG_S_LINES, LF_FIELDLIST,
    S_DEFRANGE_FRAMEPOINTER_REL, S_DEFRANGE_REGISTER, S_DEFRANGE_REGISTER_REL, begin_subsection,
    checked_u32, emit_sym_record, emit_sym_record_with_relocs, encode_cv_signed_numeric,
    finish_subsection, push_cv_addr_range,
};
use crate::model::{
    CoffGccUnwindBase, DebugLocation, DebugType, DebugTypeId, DefinedFunction, ObjectError,
    UnwindRecord, Win64UnwindCode, WinArm64UnwindData,
};

/// CodeView symbol record kind `S_FRAMEPROC` (`0x1012`).
pub(super) const S_FRAMEPROC: u16 = 0x1012;
/// CodeView symbol record kind `S_CONSTANT` (`0x1107`).
pub(super) const S_CONSTANT: u16 = 0x1107;
/// CodeView type leaf kind `LF_INDEX` (`0x1404`) for chaining `> 64 KiB` `LF_FIELDLIST`s.
pub(super) const LF_INDEX: u16 = 0x1404;
/// `CV_PROP_FWDREF` (`0x0080`) property bit on forward-declaration `LF_STRUCTURE` records.
pub(super) const CV_PROP_FWDREF: u16 = 0x0080;
/// `CV_LINES_HAVE_COLUMNS` (`0x0001`) header flag on `DEBUG_S_LINES` subsections.
pub(super) const CV_LINES_HAVE_COLUMNS: u16 = 0x0001;

// Official Microsoft `cvconst.h` (`CV_HREG_e`) AMD64 register IDs.
const CV_AMD64_RIP: u16 = 33;
const CV_AMD64_XMM0: u16 = 154; // XMM0..=XMM7 = 154..=161
const CV_AMD64_XMM8: u16 = 252; // XMM8..=XMM15 = 252..=259
const CV_AMD64_RAX: u16 = 328;
const CV_AMD64_RBX: u16 = 329;
const CV_AMD64_RCX: u16 = 330;
const CV_AMD64_RDX: u16 = 331;
const CV_AMD64_RSI: u16 = 332;
const CV_AMD64_RDI: u16 = 333;
const CV_AMD64_RBP: u16 = 334;
pub(super) const CV_AMD64_RSP: u16 = 335;
const CV_AMD64_R8: u16 = 336; // R8..=R15 = 336..=343

// Official Microsoft `cvconst.h` (`CV_HREG_e`) ARM64 register IDs.
const CV_ARM64_X0: u16 = 50; // X0..=X28 = 50..=78
const CV_ARM64_FP: u16 = 79;
const CV_ARM64_LR: u16 = 80;
pub(super) const CV_ARM64_SP: u16 = 81;
const CV_ARM64_Q0: u16 = 180; // Q0..=Q31 = 180..=211

// `FRAMEPROCSYM::flags` (`FrameProcedureOptions`) bit masks.
const FRAMEPROC_HAS_EH: u32 = 0x0000_0010;
const FRAMEPROC_HAS_SEH: u32 = 0x0000_0040;
const FRAMEPROC_ASYNC_EH: u32 = 0x0000_0200;
const FRAMEPROC_LOCAL_BASE_SHIFT: u32 = 14;
const FRAMEPROC_PARAM_BASE_SHIFT: u32 = 16;
const ENCODED_FP_STACK_PTR: u32 = 1;
const ENCODED_FP_FRAME_PTR: u32 = 2;

/// Maximum `LF_FIELDLIST` payload bytes (after the 2-byte `reclen` and 2-byte `leaf`)
/// keeping the total record strictly within the 64 KiB (`0xFFFB`) CodeView cap and 4-byte aligned.
const MAX_FIELDLIST_BODY_BYTES: usize = 0xfff0;
/// Size of one `lfIndex` entry (`leaf: u16`, `pad0: u16`, `index: u32`).
const LF_INDEX_ENTRY_BYTES: usize = 8;
/// Maximum entry payload bytes in a chunk that must also append an 8-byte `LF_INDEX`.
const MAX_FIELDLIST_CHUNK_BYTES: usize = MAX_FIELDLIST_BODY_BYTES - LF_INDEX_ENTRY_BYTES;

/// Maps an incoming DWARF register number in [`DebugLocation::Register`] to its
/// official Microsoft `cvconst.h` CodeView register ID.
///
/// Unknown / already-CodeView register numbers (e.g., pre-mapped `CV_AMD64_RCX = 330`)
/// pass through unchanged so callers passing native CodeView IDs remain compatible.
pub(super) fn map_dwarf_reg_to_cv(arch: Arch, reg: u16) -> Result<u16, ObjectError> {
    match arch {
        Arch::X86_64 => Ok(match reg {
            0 => CV_AMD64_RAX,
            1 => CV_AMD64_RDX,
            2 => CV_AMD64_RCX,
            3 => CV_AMD64_RBX,
            4 => CV_AMD64_RSI,
            5 => CV_AMD64_RDI,
            6 => CV_AMD64_RBP,
            7 => CV_AMD64_RSP,
            8..=15 => CV_AMD64_R8 + (reg - 8),
            16 => CV_AMD64_RIP,
            17..=24 => CV_AMD64_XMM0 + (reg - 17),
            25..=32 => CV_AMD64_XMM8 + (reg - 25),
            other => other,
        }),
        Arch::AArch64 => Ok(match reg {
            0..=28 => CV_ARM64_X0 + reg,
            29 => CV_ARM64_FP,
            30 => CV_ARM64_LR,
            31 => CV_ARM64_SP,
            64..=95 => CV_ARM64_Q0 + (reg - 64),
            other => other,
        }),
        Arch::Wasm32 => Err(ObjectError::EmitError(
            "CodeView register mapping is unsupported for wasm32".into(),
        )),
    }
}

/// Returns the CodeView stack-pointer register ID for `arch`.
pub(super) fn cv_stack_pointer_reg(arch: Arch) -> Result<u16, ObjectError> {
    match arch {
        Arch::X86_64 => Ok(CV_AMD64_RSP),
        Arch::AArch64 => Ok(CV_ARM64_SP),
        Arch::Wasm32 => Err(ObjectError::EmitError(
            "CodeView stack register is unsupported for wasm32".into(),
        )),
    }
}

/// Emits an `S_FRAMEPROC` (`0x1012`) record describing `func`'s stack frame and
/// base pointer register immediately after `S_GPROC32_ID` / `S_LPROC32_ID`.
pub(super) fn emit_frameproc(
    out: &mut Vec<u8>,
    func: &DefinedFunction,
) -> Result<(), ObjectError> {
    let uses_frame_offset = func
        .local_vars
        .iter()
        .any(|v| matches!(v.location, DebugLocation::FrameOffset(_)));

    let (cb_frame, cb_save_regs, has_fp, has_eh, has_seh) = match func.unwind.as_ref() {
        Some(UnwindRecord::Win64Unwind {
            frame_reg,
            codes,
            handler,
            seh_func_info,
            ..
        }) => {
            let (frame_bytes, save_bytes) = summarize_win64_codes(codes);
            (
                frame_bytes,
                save_bytes,
                *frame_reg != 0 || uses_frame_offset,
                seh_func_info.is_some(),
                handler.is_some() || seh_func_info.is_some(),
            )
        }
        Some(UnwindRecord::WinArm64Unwind {
            packed_or_xdata,
            handler,
            seh_func_info,
        }) => {
            let (frame_bytes, save_bytes, unwind_fp) = summarize_arm64_unwind_data(packed_or_xdata);
            (
                frame_bytes,
                save_bytes,
                unwind_fp || uses_frame_offset,
                seh_func_info.is_some(),
                handler.is_some() || seh_func_info.is_some(),
            )
        }
        Some(UnwindRecord::CoffGccSeh {
            base: CoffGccUnwindBase::Win64 { frame_reg, codes, .. },
            handler,
            lsda,
        }) => {
            let (frame_bytes, save_bytes) = summarize_win64_codes(codes);
            (
                frame_bytes,
                save_bytes,
                *frame_reg != 0 || uses_frame_offset,
                lsda.is_some(),
                handler.is_some() || lsda.is_some(),
            )
        }
        Some(UnwindRecord::CoffGccSeh {
            base: CoffGccUnwindBase::WinArm64(packed_or_xdata),
            handler,
            lsda,
        }) => {
            let (frame_bytes, save_bytes, unwind_fp) = summarize_arm64_unwind_data(packed_or_xdata);
            (
                frame_bytes,
                save_bytes,
                unwind_fp || uses_frame_offset,
                lsda.is_some(),
                handler.is_some() || lsda.is_some(),
            )
        }
        _ => (0, 0, uses_frame_offset, false, false),
    };

    let base_ptr = if has_fp {
        ENCODED_FP_FRAME_PTR
    } else {
        ENCODED_FP_STACK_PTR
    };
    let mut flags =
        (base_ptr << FRAMEPROC_LOCAL_BASE_SHIFT) | (base_ptr << FRAMEPROC_PARAM_BASE_SHIFT);
    if has_eh {
        flags |= FRAMEPROC_HAS_EH;
    }
    if has_seh {
        flags |= FRAMEPROC_HAS_SEH | FRAMEPROC_ASYNC_EH;
    }

    emit_sym_record(out, S_FRAMEPROC, |buf| {
        buf.extend_from_slice(&cb_frame.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // cbPad
        buf.extend_from_slice(&0u32.to_le_bytes()); // offPad
        buf.extend_from_slice(&cb_save_regs.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // offExHdlr
        buf.extend_from_slice(&0u16.to_le_bytes()); // sectExHdlr
        buf.extend_from_slice(&flags.to_le_bytes());
    })
}

fn summarize_win64_codes(codes: &[Win64UnwindCode]) -> (u32, u32) {
    let mut frame_bytes = 0u32;
    let mut save_bytes = 0u32;
    for code in codes {
        match *code {
            Win64UnwindCode::AllocSmall { size, .. } | Win64UnwindCode::AllocLarge { size, .. } => {
                frame_bytes = frame_bytes.saturating_add(size);
            }
            Win64UnwindCode::PushNonVol { .. } => {
                save_bytes = save_bytes.saturating_add(8);
            }
            _ => {}
        }
    }
    (frame_bytes, save_bytes)
}

fn summarize_arm64_unwind_data(packed_or_xdata: &WinArm64UnwindData) -> (u32, u32, bool) {
    match packed_or_xdata {
        WinArm64UnwindData::Packed(word) => {
            let frame_size = ((word >> 23) & 0x1ff) * 16;
            let reg_f = (word >> 13) & 0x7;
            let reg_i = (word >> 16) & 0xf;
            let cr = (word >> 21) & 0x3;
            let fp_count = if reg_f == 0 { 0 } else { reg_f + 1 };
            let cr_bytes = match cr {
                1 => 8,
                2 | 3 => 16,
                _ => 0,
            };
            (frame_size, reg_i * 8 + fp_count * 8 + cr_bytes, cr >= 2)
        }
        WinArm64UnwindData::Extended { unwind_codes, .. } => {
            summarize_arm64_prolog_codes(unwind_codes)
        }
    }
}

fn summarize_arm64_prolog_codes(codes: &[u8]) -> (u32, u32, bool) {
    let mut cb_frame = 0u32;
    let mut cb_save = 0u32;
    let mut has_fp = false;
    let mut i = 0usize;
    while i < codes.len() {
        let b0 = codes[i];
        match b0 {
            0x00..=0x1f => {
                cb_frame = cb_frame.saturating_add(u32::from(b0 & 0x1f) * 16);
                i += 1;
            }
            0x20..=0x3f => {
                cb_frame = cb_frame.saturating_add(u32::from(b0 & 0x1f) * 8);
                cb_save = cb_save.saturating_add(16);
                i += 1;
            }
            0x40..=0x7f => {
                cb_save = cb_save.saturating_add(16);
                i += 1;
            }
            0x80..=0xbf => {
                cb_frame = cb_frame.saturating_add((u32::from(b0 & 0x3f) + 1) * 8);
                cb_save = cb_save.saturating_add(16);
                i += 1;
            }
            0xc0..=0xc7 => {
                if i + 1 < codes.len() {
                    let units = (u32::from(b0 & 0x07) << 8) | u32::from(codes[i + 1]);
                    cb_frame = cb_frame.saturating_add(units * 16);
                }
                i += 2;
            }
            0xc8..=0xcf | 0xd6..=0xdb => {
                cb_save = cb_save.saturating_add(16);
                i += 2;
            }
            0xd0..=0xd5 | 0xdc..=0xde => {
                cb_save = cb_save.saturating_add(8);
                i += 2;
            }
            0xe0 => {
                if i + 3 < codes.len() {
                    let units = (u32::from(codes[i + 1]) << 16)
                        | (u32::from(codes[i + 2]) << 8)
                        | u32::from(codes[i + 3]);
                    cb_frame = cb_frame.saturating_add(units.saturating_mul(16));
                }
                i += 4;
            }
            0xe1 => {
                has_fp = true;
                i += 1;
            }
            0xe2 => {
                has_fp = true;
                i += 2;
            }
            0xe4 => break, // `end` terminates prolog unwind codes
            0xe6 => {
                cb_save = cb_save.saturating_add(16);
                i += 1;
            }
            0xe7 => i += 3,
            _ => i += 1,
        }
    }
    (cb_frame, cb_save, has_fp)
}

/// Emits an `S_CONSTANT` (`0x1107`) record for a compile-time constant variable.
pub(super) fn emit_constant_var(
    out: &mut Vec<u8>,
    var_ti: u32,
    name: &str,
    val: i64,
) -> Result<(), ObjectError> {
    emit_sym_record(out, S_CONSTANT, |buf| {
        buf.extend_from_slice(&var_ti.to_le_bytes());
        encode_cv_signed_numeric(buf, val);
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
    })
}

/// Emits one or more contiguous `S_DEFRANGE_*` records covering `[scope_start, scope_end)`,
/// splitting spans wider than `u16::MAX` (`65,535`) bytes into consecutive chunks.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_defrange_chunks(
    out: &mut Vec<u8>,
    relocs: &mut Vec<CvReloc>,
    arch: Arch,
    func_sym: crate::model::ObjSymbolId,
    location: &DebugLocation,
    scope_start: u32,
    scope_end: u32,
) -> Result<(), ObjectError> {
    let mut emit_one = |chunk_start: u32, chunk_len: u16| -> Result<(), ObjectError> {
        match *location {
            DebugLocation::Register(raw_reg) => {
                let cv_reg = map_dwarf_reg_to_cv(arch, raw_reg)?;
                emit_sym_record_with_relocs(out, S_DEFRANGE_REGISTER, |buf, base_off| {
                    buf.extend_from_slice(&cv_reg.to_le_bytes());
                    buf.extend_from_slice(&0u16.to_le_bytes()); // mayHaveNoName
                    push_cv_addr_range(buf, base_off, func_sym, chunk_start, chunk_len, relocs)
                })
            }
            DebugLocation::FrameOffset(off) => {
                emit_sym_record_with_relocs(out, S_DEFRANGE_FRAMEPOINTER_REL, |buf, base_off| {
                    buf.extend_from_slice(&off.to_le_bytes());
                    push_cv_addr_range(buf, base_off, func_sym, chunk_start, chunk_len, relocs)
                })
            }
            DebugLocation::StackOffset(off) => {
                let sp_reg = cv_stack_pointer_reg(arch)?;
                emit_sym_record_with_relocs(out, S_DEFRANGE_REGISTER_REL, |buf, base_off| {
                    buf.extend_from_slice(&sp_reg.to_le_bytes());
                    buf.extend_from_slice(&0u16.to_le_bytes()); // flags
                    buf.extend_from_slice(&off.to_le_bytes());
                    push_cv_addr_range(buf, base_off, func_sym, chunk_start, chunk_len, relocs)
                })
            }
            DebugLocation::ConstInt(_) => Ok(()),
        }
    };

    let total = scope_end.saturating_sub(scope_start);
    if total == 0 {
        return emit_one(scope_start, 0);
    }

    let mut cur = scope_start;
    while cur < scope_end {
        let chunk_len = (scope_end - cur).min(u32::from(u16::MAX)) as u16;
        emit_one(cur, chunk_len)?;
        cur = cur.saturating_add(u32::from(chunk_len));
    }
    Ok(())
}

/// Emits one or more `LF_FIELDLIST` records for pre-aligned member/enumerator `entries`.
///
/// When total entry bytes exceed the 64 KiB CodeView record limit, splits `entries` into a
/// reverse-emitted linked chain of `LF_FIELDLIST` records connected by `LF_INDEX` (`0x1404`)
/// so every continuation `TypeIndex` strictly precedes the record referencing it.
pub(super) fn emit_fieldlist_chunks(
    stream: &mut CvTypeStream,
    entries: &[Vec<u8>],
) -> Result<u32, ObjectError> {
    let total_bytes: usize = entries.iter().map(Vec::len).sum();
    if total_bytes <= MAX_FIELDLIST_BODY_BYTES {
        return stream.emit_record(LF_FIELDLIST, |buf| {
            for entry in entries {
                buf.extend_from_slice(entry);
            }
        });
    }

    let mut chunks: Vec<&[Vec<u8>]> = Vec::new();
    let mut start = 0usize;
    let mut acc = 0usize;
    for (idx, entry) in entries.iter().enumerate() {
        if entry.len() > MAX_FIELDLIST_CHUNK_BYTES {
            return Err(ObjectError::EmitError(format!(
                "CodeView LF_FIELDLIST entry length {} exceeds maximum chunk payload {}",
                entry.len(),
                MAX_FIELDLIST_CHUNK_BYTES
            )));
        }
        if acc + entry.len() > MAX_FIELDLIST_CHUNK_BYTES && idx > start {
            chunks.push(&entries[start..idx]);
            start = idx;
            acc = 0;
        }
        acc += entry.len();
    }
    if start < entries.len() {
        chunks.push(&entries[start..]);
    }

    let mut cont_ti: Option<u32> = None;
    for chunk in chunks.into_iter().rev() {
        let ti = stream.emit_record(LF_FIELDLIST, |buf| {
            for entry in chunk {
                buf.extend_from_slice(entry);
            }
            if let Some(next_ti) = cont_ti {
                buf.extend_from_slice(&LF_INDEX.to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes()); // pad0
                buf.extend_from_slice(&next_ti.to_le_bytes());
            }
        })?;
        cont_ti = Some(ti);
    }
    cont_ti.ok_or_else(|| ObjectError::EmitError("empty LF_FIELDLIST chunk chain".into()))
}

/// Identifies unemitted [`DebugType::Struct`] descriptors that participate in a type cycle
/// (direct self-reference or mutual recursion) and therefore need forward-declaration
/// `LF_STRUCTURE` (`CV_PROP_FWDREF`) records before full lowering.
pub(super) fn find_cyclic_structs<'a>(remaining: &[&'a DebugType]) -> Vec<&'a DebugType> {
    let mut deps: FxHashMap<DebugTypeId, Vec<DebugTypeId>> = FxHashMap::default();
    for &ty in remaining {
        let edges = match ty {
            DebugType::Primitive { .. } | DebugType::Enum { .. } => Vec::new(),
            DebugType::Pointer { pointee, .. } => pointee.iter().copied().collect(),
            DebugType::Reference { referent, .. } => vec![*referent],
            DebugType::Slice { elem, .. } | DebugType::Array { elem, .. } => vec![*elem],
            DebugType::Struct { members, .. } => members.iter().map(|m| m.type_id).collect(),
            DebugType::Function {
                return_type,
                params,
                ..
            } => {
                let mut v = params.clone();
                if let Some(rt) = return_type {
                    v.push(*rt);
                }
                v
            }
        };
        deps.insert(ty.id(), edges);
    }

    let mut cyclic = Vec::new();
    for &ty in remaining {
        let DebugType::Struct { id, .. } = ty else {
            continue;
        };
        let mut visited: FxHashSet<DebugTypeId> = FxHashSet::default();
        let mut stack: Vec<DebugTypeId> = deps.get(id).cloned().unwrap_or_default();
        while let Some(cur) = stack.pop() {
            if cur == *id {
                cyclic.push(ty);
                break;
            }
            if visited.insert(cur)
                && let Some(nexts) = deps.get(&cur)
            {
                stack.extend_from_slice(nexts);
            }
        }
    }
    cyclic
}

/// Looks up a uniquely matching `DebugType::Function` `LF_PROCEDURE` TI in `debug_types`
/// for a defined function's parameter `DebugTypeId`s so `LF_FUNC_ID` inherits a real
/// non-void return type when available.
pub(super) fn build_unique_func_sig_map(
    sorted_types: &[&DebugType],
    type_map: &FxHashMap<DebugTypeId, u32>,
) -> FxHashMap<Vec<DebugTypeId>, u32> {
    let mut by_params: FxHashMap<Vec<DebugTypeId>, Option<(Option<DebugTypeId>, u32)>> =
        FxHashMap::default();
    for &ty in sorted_types {
        if let DebugType::Function {
            id,
            return_type,
            params,
        } = ty
            && let Some(&proc_ti) = type_map.get(id)
        {
            by_params
                .entry(params.clone())
                .and_modify(|slot| {
                    if let Some((prev_ret, _)) = slot
                        && *prev_ret != *return_type
                    {
                        *slot = None; // ambiguous return types for identical param list
                    }
                })
                .or_insert(Some((*return_type, proc_ti)));
        }
    }
    by_params
        .into_iter()
        .filter_map(|(params, opt)| opt.and_then(|(ret, ti)| ret.is_some().then_some((params, ti))))
        .collect()
}

/// Emits one `DEBUG_S_LINES` subsection for `func`, enabling `CV_LINES_HAVE_COLUMNS`
/// (`0x0001`) and appending `CV_Column_t` (`offColumnStart: u16, offColumnEnd: u16`)
/// entries whenever any `LineEntry` specifies `column > 0`.
pub(super) fn emit_debug_s_lines_subsection(
    out: &mut Vec<u8>,
    relocs: &mut Vec<CvReloc>,
    func: &DefinedFunction,
    file_chksm_offsets: &[u32],
) -> Result<(), ObjectError> {
    if func.line_entries.is_empty() {
        return Ok(());
    }
    let body_start = begin_subsection(out, DEBUG_S_LINES);

    let off_con = checked_u32(out.len(), "DEBUG_S_LINES offCon offset")?;
    out.extend_from_slice(&0u32.to_le_bytes());
    relocs.push(CvReloc {
        offset: off_con,
        symbol: func.symbol.id,
        kind: CvRelocKind::SecRel,
        addend: 0,
    });
    let seg_con = checked_u32(out.len(), "DEBUG_S_LINES segCon offset")?;
    out.extend_from_slice(&0u16.to_le_bytes());
    relocs.push(CvReloc {
        offset: seg_con,
        symbol: func.symbol.id,
        kind: CvRelocKind::Section,
        addend: 0,
    });

    let has_columns = func.line_entries.iter().any(|e| e.column > 0);
    let flags: u16 = if has_columns {
        CV_LINES_HAVE_COLUMNS
    } else {
        0
    };
    out.extend_from_slice(&flags.to_le_bytes());
    let cb_con = checked_u32(func.bytes.len(), "DEBUG_S_LINES cbCon")?;
    out.extend_from_slice(&cb_con.to_le_bytes());

    let bytes_per_entry: u32 = if has_columns { 12 } else { 8 };
    let mut idx = 0usize;
    while idx < func.line_entries.len() {
        let file_id = func.line_entries[idx].file_id;
        let start = idx;
        while idx < func.line_entries.len() && func.line_entries[idx].file_id == file_id {
            idx += 1;
        }
        let group = &func.line_entries[start..idx];
        let chksm_off = file_chksm_offsets
            .get(file_id as usize)
            .copied()
            .unwrap_or(0);
        let n_lines = checked_u32(group.len(), "DEBUG_S_LINES nLines")?;
        let cb_block = n_lines
            .checked_mul(bytes_per_entry)
            .and_then(|v| v.checked_add(12))
            .ok_or_else(|| {
                ObjectError::EmitError("CodeView DEBUG_S_LINES block size overflow".into())
            })?;

        out.extend_from_slice(&chksm_off.to_le_bytes());
        out.extend_from_slice(&n_lines.to_le_bytes());
        out.extend_from_slice(&cb_block.to_le_bytes());

        for entry in group {
            out.extend_from_slice(&entry.code_offset.to_le_bytes());
            let mut line_info = entry.line & 0x00ff_ffff;
            if entry.is_stmt {
                line_info |= CV_LINE_FLAG_STATEMENT;
            }
            out.extend_from_slice(&line_info.to_le_bytes());
        }
        if has_columns {
            for entry in group {
                let col_start = entry.column.min(u32::from(u16::MAX)) as u16;
                out.extend_from_slice(&col_start.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes()); // offColumnEnd
            }
        }
    }

    finish_subsection(out, body_start)
}
