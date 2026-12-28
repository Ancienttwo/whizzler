//! Windows ARM64 packed `.pdata` unwind word decoder (`WinArm64UnwindData::Packed`).
//!
//! Per Microsoft's ARM64 Exception Handling specification, when a function using
//! packed unwind data also requires an exception handler or MSVC SEH `FuncInfo`,
//! it must be emitted as an extended `.xdata` record with `X = 1`. This module
//! unpacks the 32-bit packed `.pdata` descriptor into exact extended ARM64 unwind
//! codes and epilog scope metadata so stack unwinding remains faithful.

use crate::model::{ObjectError, WinArm64EpilogScope, WinArm64UnwindData};

/// Windows ARM64 unwind code terminator (`end`).
pub(crate) const ARM64_UNWIND_END: u8 = 0xe4;
/// Windows ARM64 unwind code `set_fp` (`mov x29, sp`).
const ARM64_UNWIND_SET_FP: u8 = 0xe1;
/// Windows ARM64 unwind code `pac_sign_lr` (`pacibsp` / `autibsp`).
const ARM64_UNWIND_PAC_SIGN_LR: u8 = 0xfc;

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
