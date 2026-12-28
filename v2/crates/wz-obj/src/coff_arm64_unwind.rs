//! Windows ARM64 packed `.pdata` unwind word decoder (`WinArm64UnwindData::Packed`).
//!
//! Per Microsoft's ARM64 Exception Handling specification, when a function using
//! packed unwind data also requires an exception handler or MSVC SEH `FuncInfo`,
//! it must be emitted as an extended `.xdata` record with `X = 1`. This module
//! unpacks the 32-bit packed `.pdata` descriptor into exact extended ARM64 unwind
//! codes and epilog scope metadata so stack unwinding remains faithful.

use object::pe as coff;

use crate::model::{ObjSymbolId, ObjectError, RelocKind, WinArm64EpilogScope, WinArm64UnwindData};

/// Windows ARM64 unwind code terminator (`end`).
pub(crate) const ARM64_UNWIND_END: u8 = 0xe4;
/// Windows ARM64 unwind code fragment separator (`end_c` for phantom prologues).
const ARM64_UNWIND_END_C: u8 = 0xe5;
/// Windows ARM64 unwind code `set_fp` (`mov x29, sp`).
const ARM64_UNWIND_SET_FP: u8 = 0xe1;
/// Windows ARM64 unwind code `pac_sign_lr` (`pacibsp` / `autibsp`).
const ARM64_UNWIND_PAC_SIGN_LR: u8 = 0xfc;
/// Maximum byte span covered by a single Windows ARM64 `.xdata` record (`0x3_ffff * 4`).
pub(crate) const WIN_ARM64_MAX_FRAG_BYTES: usize = 0x3_ffff * 4;

/// Encodes `alloc_s` (`000x_xxxx`) or `alloc_m` (`1100_0xxx xxxx_xxxx`) for `bytes`
/// (must be a non-zero multiple of 16, `<= 32752`).
fn encode_alloc(bytes: u32) -> Vec<u8> {
    let units = bytes / 16;
    debug_assert!(units > 0 && units <= 2047);
    if units <= 31 {
        vec![units as u8]
    } else {
        vec![0xc0 | ((units >> 8) as u8 & 0x07), (units & 0xff) as u8]
    }
}

/// Encodes `save_fplr` (`01zz_zzzz`): `stp x29, x30, [sp, #(z * 8)]`.
#[inline]
fn encode_save_fplr(off: u32) -> u8 {
    let z = (off / 8) as u8;
    debug_assert!(z <= 63);
    0x40 | (z & 0x3f)
}

/// Encodes `save_fplr_x` (`10zz_zzzz`): `stp x29, x30, [sp, #-(z + 1) * 8]!`.
#[inline]
fn encode_save_fplr_x(bytes: u32) -> u8 {
    let z = (bytes / 8 - 1) as u8;
    debug_assert!(z <= 63);
    0x80 | (z & 0x3f)
}

/// Encodes `save_regp` (`1100_10xx xxzz_zzzz`): `stp x(19+x), x(20+x), [sp, #(z * 8)]`.
#[inline]
fn encode_save_regp(x: u8, off: u32) -> [u8; 2] {
    let z = (off / 8) as u8;
    debug_assert!(x <= 10 && z <= 63);
    [0xc8 | ((x >> 2) & 0x03), ((x & 0x03) << 6) | (z & 0x3f)]
}

/// Encodes `save_regp_x` (`1100_11xx xxzz_zzzz`): `stp x(19+x), x(20+x), [sp, #-(z + 1) * 8]!`.
#[inline]
fn encode_save_regp_x(x: u8, bytes: u32) -> [u8; 2] {
    let z = (bytes / 8 - 1) as u8;
    debug_assert!(x <= 10 && z <= 63);
    [0xcc | ((x >> 2) & 0x03), ((x & 0x03) << 6) | (z & 0x3f)]
}

/// Encodes `save_reg` (`1101_00xx xxzz_zzzz`): `str x(19+x), [sp, #(z * 8)]` (`x = 11` is `lr`).
#[inline]
fn encode_save_reg(x: u8, off: u32) -> [u8; 2] {
    let z = (off / 8) as u8;
    debug_assert!(x <= 11 && z <= 63);
    [0xd0 | ((x >> 2) & 0x03), ((x & 0x03) << 6) | (z & 0x3f)]
}

/// Encodes `save_reg_x` (`1101_010x xxxz_zzzz`): `str x(19+x), [sp, #-(z + 1) * 8]!` (`x = 11` is `lr`).
#[inline]
fn encode_save_reg_x(x: u8, bytes: u32) -> [u8; 2] {
    let z = (bytes / 8 - 1) as u8;
    debug_assert!(x <= 11 && z <= 31);
    [0xd4 | ((x >> 3) & 0x01), ((x & 0x07) << 5) | (z & 0x1f)]
}

/// Encodes `save_lrpair` (`1101_011x xxzz_zzzz`): `stp x(19+2*x), lr, [sp, #(z * 8)]`.
#[inline]
fn encode_save_lrpair(x: u8, off: u32) -> [u8; 2] {
    let z = (off / 8) as u8;
    debug_assert!(x <= 5 && z <= 63);
    [0xd6 | ((x >> 2) & 0x01), ((x & 0x03) << 6) | (z & 0x3f)]
}

/// Encodes `save_fregp` (`1101_100x xxzz_zzzz`): `stp d(8+x), d(9+x), [sp, #(z * 8)]`.
#[inline]
fn encode_save_fregp(x: u8, off: u32) -> [u8; 2] {
    let z = (off / 8) as u8;
    debug_assert!(x <= 6 && z <= 63);
    [0xd8 | ((x >> 2) & 0x01), ((x & 0x03) << 6) | (z & 0x3f)]
}

/// Encodes `save_fregp_x` (`1101_101x xxzz_zzzz`): `stp d(8+x), d(9+x), [sp, #-(z + 1) * 8]!`.
#[inline]
fn encode_save_fregp_x(x: u8, bytes: u32) -> [u8; 2] {
    let z = (bytes / 8 - 1) as u8;
    debug_assert!(x <= 6 && z <= 63);
    [0xda | ((x >> 2) & 0x01), ((x & 0x03) << 6) | (z & 0x3f)]
}

/// Encodes `save_freg` (`1101_110x xxzz_zzzz`): `str d(8+x), [sp, #(z * 8)]`.
#[inline]
fn encode_save_freg(x: u8, off: u32) -> [u8; 2] {
    let z = (off / 8) as u8;
    debug_assert!(x <= 7 && z <= 63);
    [0xdc | ((x >> 2) & 0x01), ((x & 0x03) << 6) | (z & 0x3f)]
}

/// Encodes `save_freg_x` (`1101_1110 xxxz_zzzz`): `str d(8+x), [sp, #-(z + 1) * 8]!`.
#[inline]
fn encode_save_freg_x(x: u8, bytes: u32) -> [u8; 2] {
    let z = (bytes / 8 - 1) as u8;
    debug_assert!(x <= 7 && z <= 31);
    [0xde, ((x & 0x07) << 5) | (z & 0x1f)]
}

/// Unpacks a Windows ARM64 32-bit packed `.pdata` unwind word into extended `.xdata`
/// `(epilog_in_header, epilog_scopes, unwind_codes)` per Microsoft's ARM64 Exception
/// Handling specification.
///
/// Bit layout of `packed`:
/// - `[1:0]`   `Flag`: `1` = canonical prolog/epilog, `2` = fragment without prolog/epilog (`0`/`3` invalid)
/// - `[12:2]`  `FunctionLength`: length in 32-bit words
/// - `[15:13]` `RegF`: `0` = none, `1..=7` = `RegF + 1` FP regs (`d8..=d15`)
/// - `[19:16]` `RegI`: `0..=10` integer regs (`x19..=x28`)
/// - `[20]`    `H`: homes integer argument registers (`x0..=x7`, 64 bytes)
/// - `[22:21]` `CR`: `0` = unchained, `1` = unchained + `lr`, `2` = chained + `pacibsp`, `3` = chained `<fp, lr>`
/// - `[31:23]` `FrameSize`: total frame size in 16-byte units (`0..=511`)
pub fn unpack_win_arm64_packed_unwind(
    packed: u32,
) -> Result<(bool, Vec<WinArm64EpilogScope>, Vec<u8>), ObjectError> {
    let flag = packed & 0x3;
    if flag != 1 && flag != 2 {
        return Err(ObjectError::EmitError(format!(
            "WinArm64 packed unwind word 0x{packed:08x} has invalid Flag={flag} (expected 1 or 2)"
        )));
    }
    let reg_f = ((packed >> 13) & 0x7) as u8;
    let reg_i = ((packed >> 16) & 0xf) as u8;
    if reg_i > 10 {
        return Err(ObjectError::EmitError(format!(
            "WinArm64 packed unwind word 0x{packed:08x} has invalid RegI={reg_i} (max 10)"
        )));
    }
    let fp_count = if reg_f == 0 { 0 } else { reg_f + 1 };
    let h = ((packed >> 20) & 0x1) != 0;
    let cr = ((packed >> 21) & 0x3) as u8;
    let frame_size = ((packed >> 23) & 0x1ff) * 16;

    let int_sz = u32::from(reg_i) * 8 + if cr == 1 { 8 } else { 0 };
    let fp_sz = u32::from(fp_count) * 8;
    let home_sz = if h { 64 } else { 0 };
    let sav_sz = (int_sz + fp_sz + home_sz + 0xf) & !0xf;
    let min_frame = sav_sz + if cr >= 2 { 16 } else { 0 };
    if frame_size < min_frame {
        return Err(ObjectError::EmitError(format!(
            "WinArm64 packed unwind word 0x{packed:08x} has FrameSize={frame_size} < minimum required {min_frame}"
        )));
    }
    let loc_sz = frame_size - sav_sz;

    // Collect canonical prolog operations in forward execution order, then reverse.
    let mut prolog_ops: Vec<Vec<u8>> = Vec::new();

    // Stage 1: PAC return-address signing (CR == 2).
    if cr == 2 {
        prolog_ops.push(vec![ARM64_UNWIND_PAC_SIGN_LR]);
    }

    // Stage 2: Callee-saved integer/LR/FP register save area + optional x0..x7 homing.
    if sav_sz > 0 {
        if reg_i == 0 && cr != 1 && fp_count == 0 {
            // Homing-only area (`H == 1`, `sav_sz == 64`).
            prolog_ops.push(encode_alloc(sav_sz));
        } else {
            let mut first = true;
            let mut off = 0u32;

            // Integer pairs: (x19, x20), (x21, x22), ...
            let mut i = 0u8;
            while i + 1 < reg_i {
                if first {
                    prolog_ops.push(encode_save_regp_x(i, sav_sz).to_vec());
                    first = false;
                } else {
                    prolog_ops.push(encode_save_regp(i, off).to_vec());
                }
                off += 16;
                i += 2;
            }

            // Remaining odd integer register and/or unchained LR (CR == 1).
            if i < reg_i {
                if cr == 1 {
                    if first {
                        prolog_ops.push(encode_alloc(sav_sz));
                        prolog_ops.push(encode_save_lrpair(i / 2, 0).to_vec());
                        first = false;
                    } else {
                        prolog_ops.push(encode_save_lrpair(i / 2, off).to_vec());
                    }
                    off += 16;
                } else {
                    if first {
                        prolog_ops.push(encode_save_reg_x(i, sav_sz).to_vec());
                        first = false;
                    } else {
                        prolog_ops.push(encode_save_reg(i, off).to_vec());
                    }
                    off += 8;
                }
            } else if cr == 1 {
                // `x = 11` encodes `x30` (`lr`).
                if first {
                    prolog_ops.push(encode_save_reg_x(11, sav_sz).to_vec());
                    first = false;
                } else {
                    prolog_ops.push(encode_save_reg(11, off).to_vec());
                }
                off += 8;
            }

            // Floating-point pairs: (d8, d9), (d10, d11), ...
            let mut f = 0u8;
            while f + 1 < fp_count {
                if first {
                    prolog_ops.push(encode_save_fregp_x(f, sav_sz).to_vec());
                    first = false;
                } else {
                    prolog_ops.push(encode_save_fregp(f, off).to_vec());
                }
                off += 16;
                f += 2;
            }

            // Remaining odd floating-point register (d10, d12, or d14).
            if f < fp_count {
                if first {
                    prolog_ops.push(encode_save_freg_x(f, sav_sz).to_vec());
                } else {
                    prolog_ops.push(encode_save_freg(f, off).to_vec());
                }
            }
        }
    }

    // Stage 3: Frame chain (`CR == 2 | 3`) and local stack allocation (`loc_sz`).
    if cr >= 2 {
        if loc_sz <= 512 {
            prolog_ops.push(vec![encode_save_fplr_x(loc_sz)]);
        } else {
            prolog_ops.push(encode_alloc(loc_sz));
            prolog_ops.push(vec![encode_save_fplr(0)]);
        }
        prolog_ops.push(vec![ARM64_UNWIND_SET_FP]);
    } else if loc_sz > 0 {
        prolog_ops.push(encode_alloc(loc_sz));
    }

    let mut unwind_codes = Vec::new();
    for op in prolog_ops.into_iter().rev() {
        unwind_codes.extend_from_slice(&op);
    }
    unwind_codes.push(ARM64_UNWIND_END);

    if flag == 2 {
        // Function fragment without prolog/epilog (`E = 0`, `EpilogCount = 0`).
        Ok((false, Vec::new(), unwind_codes))
    } else if cr >= 2 {
        // `unwind_codes[0]` is `set_fp` (prolog-only); epilog shares the exact tail starting at index 1.
        Ok((
            true,
            vec![WinArm64EpilogScope {
                start_offset: 0,
                start_index: 1,
            }],
            unwind_codes,
        ))
    } else {
        // Canonical epilog is the exact reverse of the prolog (shares codes from index 0).
        Ok((true, Vec::new(), unwind_codes))
    }
}

/// Resolves a [`WinArm64UnwindData`] into padded extended `.xdata` components
/// `(epilog_in_header, epilog_scopes, padded_codes)` ready for `.xdata` header encoding.
pub(crate) fn resolve_win_arm64_xdata(
    packed_or_xdata: &WinArm64UnwindData,
) -> Result<(bool, Vec<WinArm64EpilogScope>, Vec<u8>), ObjectError> {
    let (epilog_in_header, epilog_scopes, mut padded_codes) = match packed_or_xdata {
        WinArm64UnwindData::Extended {
            epilog_in_header,
            epilog_scopes,
            unwind_codes,
        } => (*epilog_in_header, epilog_scopes.clone(), unwind_codes.clone()),
        WinArm64UnwindData::Packed(word) => unpack_win_arm64_packed_unwind(*word)?,
    };
    if padded_codes.is_empty() {
        padded_codes.push(ARM64_UNWIND_END);
    }
    while !padded_codes.len().is_multiple_of(4) {
        padded_codes.push(ARM64_UNWIND_END);
    }
    Ok((epilog_in_header, epilog_scopes, padded_codes))
}

/// One encoded Windows ARM64 `.xdata` fragment (starting at `start_offset` within the function).
pub(crate) struct WinArm64XdataFragment {
    pub start_offset: u32,
    pub record: Vec<u8>,
}

/// Encodes one or more Windows ARM64 `.xdata` records covering `[0, func_len)`.
///
/// Functions `<= 0x3_ffff * 4` bytes emit a single `.xdata` record; `Extended` functions
/// exceeding 1 MiB are split into contiguous `<= 0x3_ffff * 4`-byte fragments in ascending
/// offset order with rebased epilog scopes and `end_c` phantom prologues on fragments `k >= 1`.
pub(crate) fn build_win_arm64_xdata_fragments(
    func_len: usize,
    packed_or_xdata: &WinArm64UnwindData,
    has_handler: bool,
) -> Result<Vec<WinArm64XdataFragment>, ObjectError> {
    if !func_len.is_multiple_of(4) {
        return Err(ObjectError::EmitError(format!(
            "WinArm64 function length {func_len} is not 4-byte aligned"
        )));
    }
    let (epilog_in_header, epilog_scopes, padded_codes) = resolve_win_arm64_xdata(packed_or_xdata)?;

    if func_len <= WIN_ARM64_MAX_FRAG_BYTES {
        let record = encode_win_arm64_xdata_record(
            func_len,
            has_handler,
            epilog_in_header,
            &epilog_scopes,
            &padded_codes,
        )?;
        return Ok(vec![WinArm64XdataFragment {
            start_offset: 0,
            record,
        }]);
    }

    let WinArm64UnwindData::Extended {
        unwind_codes: raw_codes,
        ..
    } = packed_or_xdata
    else {
        return Err(ObjectError::EmitError(format!(
            "WinArm64 Packed function length {func_len} exceeds 18-bit word limit ({WIN_ARM64_MAX_FRAG_BYTES} bytes)"
        )));
    };

    let can_prepend_end_c = raw_codes.len() < 1020
        && epilog_scopes.iter().all(|s| s.start_index < 1023);
    let (phantom_codes, phantom_shift): (Vec<u8>, u16) = if can_prepend_end_c {
        let mut codes = Vec::with_capacity(raw_codes.len() + 5);
        codes.push(ARM64_UNWIND_END_C);
        codes.extend_from_slice(raw_codes);
        if raw_codes.is_empty() {
            codes.push(ARM64_UNWIND_END);
        }
        while !codes.len().is_multiple_of(4) {
            codes.push(ARM64_UNWIND_END);
        }
        (codes, 1)
    } else {
        (padded_codes.clone(), 0)
    };

    let num_frags = func_len.div_ceil(WIN_ARM64_MAX_FRAG_BYTES);
    let mut fragments = Vec::with_capacity(num_frags);
    for k in 0..num_frags {
        let frag_start = k * WIN_ARM64_MAX_FRAG_BYTES;
        let frag_end = (frag_start + WIN_ARM64_MAX_FRAG_BYTES).min(func_len);
        let frag_len = frag_end - frag_start;
        let is_last = k + 1 == num_frags;
        let frag_start_u32 = u32::try_from(frag_start).map_err(|_| {
            ObjectError::EmitError("WinArm64 fragment start offset exceeds u32::MAX".into())
        })?;
        let frag_end_u32 = u32::try_from(frag_end).map_err(|_| {
            ObjectError::EmitError("WinArm64 fragment end offset exceeds u32::MAX".into())
        })?;

        let record = if k == 0 {
            let frag_scopes: Vec<WinArm64EpilogScope> = if epilog_in_header {
                Vec::new()
            } else {
                epilog_scopes
                    .iter()
                    .filter(|s| s.start_offset < frag_end_u32)
                    .cloned()
                    .collect()
            };
            encode_win_arm64_xdata_record(frag_len, has_handler, false, &frag_scopes, &padded_codes)?
        } else {
            let frag_e = epilog_in_header && is_last;
            let frag_scopes: Vec<WinArm64EpilogScope> = if epilog_in_header {
                if is_last {
                    let start_index = epilog_scopes
                        .first()
                        .map(|s| s.start_index)
                        .unwrap_or(0)
                        + phantom_shift;
                    vec![WinArm64EpilogScope {
                        start_offset: 0,
                        start_index,
                    }]
                } else {
                    Vec::new()
                }
            } else {
                epilog_scopes
                    .iter()
                    .filter(|s| {
                        s.start_offset >= frag_start_u32
                            && (s.start_offset < frag_end_u32
                                || (is_last && s.start_offset == frag_end_u32))
                    })
                    .map(|s| WinArm64EpilogScope {
                        start_offset: s.start_offset - frag_start_u32,
                        start_index: s.start_index + phantom_shift,
                    })
                    .collect()
            };
            encode_win_arm64_xdata_record(
                frag_len,
                has_handler,
                frag_e,
                &frag_scopes,
                &phantom_codes,
            )?
        };
        fragments.push(WinArm64XdataFragment {
            start_offset: frag_start_u32,
            record,
        });
    }
    Ok(fragments)
}

fn encode_win_arm64_xdata_record(
    frag_len: usize,
    has_handler: bool,
    epilog_in_header: bool,
    epilog_scopes: &[WinArm64EpilogScope],
    padded_codes: &[u8],
) -> Result<Vec<u8>, ObjectError> {
    let code_words = u32::try_from(padded_codes.len() / 4)
        .map_err(|_| ObjectError::EmitError("WinArm64 unwind code_words overflow".into()))?;
    if code_words > 0xff {
        return Err(ObjectError::EmitError(format!(
            "WinArm64 unwind code_words {code_words} exceeds 8-bit maximum 255"
        )));
    }
    if !frag_len.is_multiple_of(4) || frag_len > WIN_ARM64_MAX_FRAG_BYTES {
        return Err(ObjectError::EmitError(format!(
            "WinArm64 fragment length {frag_len} violates 4-byte alignment or 18-bit word limit"
        )));
    }
    let func_words = (frag_len / 4) as u32;
    let x_bit = u32::from(has_handler);
    let e_bit = u32::from(epilog_in_header);
    let epilog_count_or_idx = if epilog_in_header {
        epilog_scopes
            .first()
            .map(|s| u32::from(s.start_index))
            .unwrap_or(0)
    } else {
        u32::try_from(epilog_scopes.len())
            .map_err(|_| ObjectError::EmitError("WinArm64 epilog_scopes count overflow".into()))?
    };
    if epilog_count_or_idx > 0xffff {
        return Err(ObjectError::EmitError(format!(
            "WinArm64 epilog count/index {epilog_count_or_idx} exceeds 16-bit maximum 65535"
        )));
    }

    let mut record = Vec::new();
    if epilog_count_or_idx <= 31 && code_words <= 31 {
        let hdr = (func_words & 0x3_ffff)
            | (x_bit << 20)
            | (e_bit << 21)
            | ((epilog_count_or_idx & 0x1f) << 22)
            | ((code_words & 0x1f) << 27);
        record.extend_from_slice(&hdr.to_le_bytes());
    } else {
        let hdr = (func_words & 0x3_ffff) | (x_bit << 20) | (e_bit << 21);
        let ext_hdr = (epilog_count_or_idx & 0xffff) | ((code_words & 0xff) << 16);
        record.extend_from_slice(&hdr.to_le_bytes());
        record.extend_from_slice(&ext_hdr.to_le_bytes());
    }

    if !epilog_in_header {
        for scope in epilog_scopes {
            let w = ((scope.start_offset / 4) & 0x3_ffff)
                | ((u32::from(scope.start_index) & 0x3ff) << 22);
            record.extend_from_slice(&w.to_le_bytes());
        }
    }
    record.extend_from_slice(padded_codes);
    Ok(record)
}

fn arm64_ldst_shift_from_kind(kind: RelocKind) -> Option<u32> {
    match kind {
        RelocKind::Arm64PageOff12LdSt1 => Some(0),
        RelocKind::Arm64PageOff12LdSt2 => Some(1),
        RelocKind::Arm64PageOff12LdSt4 => Some(2),
        RelocKind::Arm64PageOff12LdSt8 => Some(3),
        RelocKind::Arm64PageOff12LdSt16 => Some(4),
        _ => None,
    }
}

fn arm64_ldst_shift_from_insn(insn: u32) -> u32 {
    let size = (insn >> 30) & 0x3;
    let v = (insn >> 26) & 0x1;
    let opc = (insn >> 22) & 0x3;
    if v == 1 && size == 0 && (opc & 0x2) != 0 {
        4
    } else {
        size
    }
}

/// Validates a Windows ARM64 function length and [`WinArm64UnwindData`] descriptor
/// (shared between [`crate::model::UnwindRecord::WinArm64Unwind`] and
/// [`crate::model::UnwindRecord::CoffGccSeh`]).
pub(crate) fn validate_win_arm64_unwind_data(
    owner: ObjSymbolId,
    code_len: u64,
    packed_or_xdata: &WinArm64UnwindData,
) -> Result<(), ObjectError> {
    if !code_len.is_multiple_of(4) {
        return Err(ObjectError::InvalidUnwindRecord {
            symbol: owner,
            reason: format!("WinArm64 function length {code_len} must be a multiple of 4 bytes"),
        });
    }
    if matches!(packed_or_xdata, WinArm64UnwindData::Packed(_))
        && code_len > WIN_ARM64_MAX_FRAG_BYTES as u64
    {
        return Err(ObjectError::InvalidUnwindRecord {
            symbol: owner,
            reason: format!(
                "WinArm64 Packed function length {code_len} exceeds 18-bit word maximum ({WIN_ARM64_MAX_FRAG_BYTES} bytes)"
            ),
        });
    }
    match packed_or_xdata {
        WinArm64UnwindData::Packed(w) => {
            if (w & 0x3) == 0 {
                return Err(ObjectError::InvalidUnwindRecord {
                    symbol: owner,
                    reason: format!(
                        "WinArm64 Packed unwind word 0x{w:08x} must have non-zero Flag bits [1:0]"
                    ),
                });
            }
        }
        WinArm64UnwindData::Extended {
            epilog_scopes,
            unwind_codes,
            ..
        } => {
            if unwind_codes.len() > 1020 {
                return Err(ObjectError::InvalidUnwindRecord {
                    symbol: owner,
                    reason: format!(
                        "WinArm64 unwind_codes length {} exceeds 1020-byte maximum (255 code words)",
                        unwind_codes.len()
                    ),
                });
            }
            if epilog_scopes.len() > usize::from(u16::MAX) {
                return Err(ObjectError::InvalidUnwindRecord {
                    symbol: owner,
                    reason: format!(
                        "WinArm64 epilog_scopes count {} exceeds 65535 maximum",
                        epilog_scopes.len()
                    ),
                });
            }
            for scope in epilog_scopes {
                if scope.start_index > 1023 {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!(
                            "WinArm64 epilog start_index {} exceeds 10-bit maximum 1023",
                            scope.start_index
                        ),
                    });
                }
                if !scope.start_offset.is_multiple_of(4)
                    || u64::from(scope.start_offset) > code_len
                {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!(
                            "WinArm64 epilog start_offset {} must be 4-byte aligned and within function length {code_len}",
                            scope.start_offset
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Validates addend bounds for COFF ARM64 instruction-immediate relocations.
pub(crate) fn validate_coff_arm64_reloc_addend(
    owner: ObjSymbolId,
    kind: RelocKind,
    addend: i64,
) -> Result<(), ObjectError> {
    let reject = |reason: &str| {
        Err(ObjectError::InvalidRelocationAddend {
            symbol: owner,
            kind,
            addend,
            reason: reason.into(),
        })
    };

    match kind {
        RelocKind::Arm64Branch26 | RelocKind::Arm64Call26 | RelocKind::CoffArm64Branch26 => {
            const MIN: i64 = -(1 << 27);
            const MAX: i64 = (1 << 27) - 4;
            if (addend & 3) != 0 || !(MIN..=MAX).contains(&addend) {
                return reject(
                    "COFF ARM64 BRANCH26 addend must be 4-byte aligned within signed 28-bit range",
                );
            }
        }
        RelocKind::Arm64Page21 | RelocKind::CoffArm64PageBaseRel21 => {
            const MIN: i64 = -(1 << 20);
            const MAX: i64 = (1 << 20) - 1;
            if !(MIN..=MAX).contains(&addend) {
                return reject("COFF ARM64 PAGEBASE_REL21 addend must fit in signed 21-bit byte range");
            }
        }
        RelocKind::Arm64PageOff12
        | RelocKind::CoffArm64PageOffset12A
        | RelocKind::CoffArm64SecRelLow12A => {
            if !(0..=0xfff).contains(&addend) {
                return reject("COFF ARM64 12-bit ADD addend must be within 0..=4095");
            }
        }
        RelocKind::CoffArm64SecRelHigh12A => {
            if !(0..=0x00ff_ffff).contains(&addend) {
                return reject("COFF ARM64 SECREL_HIGH12A addend must be within 0..=0xFFFFFF");
            }
        }
        RelocKind::Arm64PageOff12LdSt1
        | RelocKind::Arm64PageOff12LdSt2
        | RelocKind::Arm64PageOff12LdSt4
        | RelocKind::Arm64PageOff12LdSt8
        | RelocKind::Arm64PageOff12LdSt16 => {
            let shift = arm64_ldst_shift_from_kind(kind).unwrap_or(0);
            let mask = (1i64 << shift) - 1;
            if addend < 0 || (addend & mask) != 0 || (addend >> shift) > 0xfff {
                return reject(
                    "COFF ARM64 PAGEOFFSET_12L addend must be non-negative, access-aligned, and fit in scaled 12-bit imm",
                );
            }
        }
        RelocKind::CoffArm64PageOffset12L | RelocKind::CoffArm64SecRelLow12L => {
            if !(0..=(0xfff * 16)).contains(&addend) {
                return reject(
                    "COFF ARM64 12L load/store addend must be non-negative and within scaled 12-bit range",
                );
            }
        }
        _ if addend != 0 => {
            return reject("COFF ARM64 instruction relocation does not accept a non-zero addend");
        }
        _ => {}
    }
    Ok(())
}

/// Encodes a non-zero explicit addend into the 32-bit AArch64 instruction word at `bytes[offset..offset + 4]`.
pub(crate) fn encode_coff_arm64_reloc_addend(
    bytes: &mut [u8],
    offset: usize,
    owner: ObjSymbolId,
    kind: RelocKind,
    addend: i64,
) -> Result<(), ObjectError> {
    if addend == 0 {
        return Ok(());
    }
    validate_coff_arm64_reloc_addend(owner, kind, addend)?;

    let end = offset.checked_add(4).ok_or_else(|| {
        ObjectError::EmitError("COFF ARM64 relocation instruction offset overflow".into())
    })?;
    let bytes_len = bytes.len();
    let slot = bytes.get_mut(offset..end).ok_or_else(|| {
        ObjectError::EmitError(format!(
            "COFF ARM64 relocation at offset {offset} out of bounds (len {bytes_len})"
        ))
    })?;
    let mut insn = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);

    let overflow_err = |reason: &str| ObjectError::InvalidRelocationAddend {
        symbol: owner,
        kind,
        addend,
        reason: reason.into(),
    };

    match kind {
        RelocKind::Arm64Branch26 | RelocKind::Arm64Call26 | RelocKind::CoffArm64Branch26 => {
            let cur = (((insn & 0x03ff_ffff) as i32) << 6) >> 6;
            let next = i64::from(cur) + (addend >> 2);
            const MIN_IMM: i64 = -(1 << 25);
            const MAX_IMM: i64 = (1 << 25) - 1;
            if !(MIN_IMM..=MAX_IMM).contains(&next) {
                return Err(overflow_err("COFF ARM64 BRANCH26 combined imm26 overflows"));
            }
            insn = (insn & !0x03ff_ffff) | ((next as u32) & 0x03ff_ffff);
        }
        RelocKind::Arm64Page21 | RelocKind::CoffArm64PageBaseRel21 => {
            let immlo = (insn >> 29) & 0x3;
            let immhi = (insn >> 5) & 0x7_ffff;
            let cur_raw = (immhi << 2) | immlo;
            let cur = ((cur_raw as i32) << 11) >> 11;
            let next = i64::from(cur) + addend;
            const MIN_IMM: i64 = -(1 << 20);
            const MAX_IMM: i64 = (1 << 20) - 1;
            if !(MIN_IMM..=MAX_IMM).contains(&next) {
                return Err(overflow_err("COFF ARM64 PAGEBASE_REL21 combined imm21 overflows"));
            }
            let enc = (next as u32) & 0x001f_ffff;
            let new_immlo = enc & 0x3;
            let new_immhi = (enc >> 2) & 0x7_ffff;
            insn = (insn & !((0x3 << 29) | (0x7_ffff << 5))) | (new_immlo << 29) | (new_immhi << 5);
        }
        RelocKind::Arm64PageOff12
        | RelocKind::CoffArm64PageOffset12A
        | RelocKind::CoffArm64SecRelLow12A => {
            let cur = u64::from((insn >> 10) & 0xfff);
            let next = cur + (addend as u64);
            if next > 0xfff {
                return Err(overflow_err("COFF ARM64 12-bit ADD combined imm12 overflows"));
            }
            insn = (insn & !(0xfff << 10)) | ((next as u32) << 10);
        }
        RelocKind::CoffArm64SecRelHigh12A => {
            let cur = u64::from((insn >> 10) & 0xfff);
            let next = cur + ((addend as u64) >> 12);
            if next > 0xfff {
                return Err(overflow_err("COFF ARM64 SECREL_HIGH12A combined imm12 overflows"));
            }
            insn = (insn & !(0xfff << 10)) | ((next as u32) << 10);
        }
        RelocKind::Arm64PageOff12LdSt1
        | RelocKind::Arm64PageOff12LdSt2
        | RelocKind::Arm64PageOff12LdSt4
        | RelocKind::Arm64PageOff12LdSt8
        | RelocKind::Arm64PageOff12LdSt16
        | RelocKind::CoffArm64PageOffset12L
        | RelocKind::CoffArm64SecRelLow12L => {
            let shift = arm64_ldst_shift_from_kind(kind)
                .unwrap_or_else(|| arm64_ldst_shift_from_insn(insn));
            let mask = (1i64 << shift) - 1;
            if addend < 0 || (addend & mask) != 0 || (addend >> shift) > 0xfff {
                return Err(overflow_err(
                    "COFF ARM64 12L load/store addend violates instruction access alignment or 12-bit scale",
                ));
            }
            let cur = u64::from((insn >> 10) & 0xfff);
            let next = cur + ((addend as u64) >> shift);
            if next > 0xfff {
                return Err(overflow_err("COFF ARM64 12L load/store combined imm12 overflows"));
            }
            insn = (insn & !(0xfff << 10)) | ((next as u32) << 10);
        }
        _ => {
            return Err(overflow_err(
                "unsupported COFF ARM64 instruction relocation for explicit addend",
            ));
        }
    }

    slot.copy_from_slice(&insn.to_le_bytes());
    Ok(())
}

/// Maps a raw PE/COFF ARM64 instruction relocation type to its [`RelocKind`] and encodes
/// a non-zero implicit addend directly into `bytes[offset..offset + 4]`.
pub(crate) fn try_encode_coff_arm64_reloc_addend_raw(
    bytes: &mut [u8],
    offset: usize,
    typ: u16,
    addend: i64,
) -> Option<Result<(), ObjectError>> {
    let kind = match typ {
        coff::IMAGE_REL_ARM64_BRANCH26 => RelocKind::CoffArm64Branch26,
        coff::IMAGE_REL_ARM64_PAGEBASE_REL21 => RelocKind::CoffArm64PageBaseRel21,
        coff::IMAGE_REL_ARM64_PAGEOFFSET_12A => RelocKind::CoffArm64PageOffset12A,
        coff::IMAGE_REL_ARM64_PAGEOFFSET_12L => RelocKind::CoffArm64PageOffset12L,
        coff::IMAGE_REL_ARM64_SECREL_LOW12A => RelocKind::CoffArm64SecRelLow12A,
        coff::IMAGE_REL_ARM64_SECREL_HIGH12A => RelocKind::CoffArm64SecRelHigh12A,
        coff::IMAGE_REL_ARM64_SECREL_LOW12L => RelocKind::CoffArm64SecRelLow12L,
        _ => return None,
    };
    Some(encode_coff_arm64_reloc_addend(
        bytes,
        offset,
        ObjSymbolId(0),
        kind,
        addend,
    ))
}
