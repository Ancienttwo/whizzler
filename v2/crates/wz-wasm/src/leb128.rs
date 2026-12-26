//! LEB128 variable-length and 5-byte relocatable fixed-width integer encodings
//! for the WebAssembly binary format and `tool-conventions` Linking v2 relocations.

/// Encodes an unsigned 32-bit integer in canonical minimal ULEB128.
#[inline]
pub fn write_uleb128_u32(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Encodes an unsigned 64-bit integer in canonical minimal ULEB128.
#[inline]
pub fn write_uleb128_u64(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Encodes a signed 32-bit integer in canonical minimal SLEB128.
#[inline]
pub fn write_sleb128_i32(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Encodes a signed 64-bit integer in canonical minimal SLEB128.
#[inline]
pub fn write_sleb128_i64(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Encodes an unsigned 32-bit integer as an exact 5-byte padded ULEB128 immediate
/// required for relocatable Wasm immediates (`R_WASM_FUNCTION_INDEX_LEB`,
/// `R_WASM_TYPE_INDEX_LEB`, `R_WASM_GLOBAL_INDEX_LEB`, `R_WASM_MEMORY_ADDR_LEB`, etc.).
#[inline]
pub fn write_fixed_uleb32(out: &mut Vec<u8>, val: u32) {
    out.push(((val & 0x7F) as u8) | 0x80);
    out.push((((val >> 7) & 0x7F) as u8) | 0x80);
    out.push((((val >> 14) & 0x7F) as u8) | 0x80);
    out.push((((val >> 21) & 0x7F) as u8) | 0x80);
    out.push(((val >> 28) & 0x0F) as u8);
}

/// Encodes a signed 32-bit integer as an exact 5-byte padded SLEB128 immediate
/// required for relocatable Wasm immediates (`R_WASM_MEMORY_ADDR_SLEB`,
/// `R_WASM_TABLE_INDEX_SLEB`, etc.).
#[inline]
pub fn write_fixed_sleb32(out: &mut Vec<u8>, val: i32) {
    out.push(((val & 0x7F) as u8) | 0x80);
    out.push((((val >> 7) & 0x7F) as u8) | 0x80);
    out.push((((val >> 14) & 0x7F) as u8) | 0x80);
    out.push((((val >> 21) & 0x7F) as u8) | 0x80);
    out.push(((val >> 28) & 0x7F) as u8);
}

/// Decodes a ULEB128 `u32` from `data[*pos..]`, advancing `*pos`.
pub fn read_uleb128_u32(data: &[u8], pos: &mut usize) -> Option<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    for _ in 0..5 {
        let byte = *data.get(*pos)?;
        *pos += 1;
        let low = u32::from(byte & 0x7F);
        if shift == 28 && low > 0x0F {
            return None;
        }
        result |= low << shift;
        if (byte & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

/// Decodes an SLEB128 `i32` from `data[*pos..]`, advancing `*pos`.
pub fn read_sleb128_i32(data: &[u8], pos: &mut usize) -> Option<i32> {
    let mut result = 0i32;
    let mut shift = 0u32;
    for _ in 0..5 {
        let byte = *data.get(*pos)?;
        *pos += 1;
        let low = i32::from(byte & 0x7F);
        result |= low.wrapping_shl(shift);
        shift += 7;
        if (byte & 0x80) == 0 {
            if shift < 32 && (byte & 0x40) != 0 {
                result |= !0i32 << shift;
            }
            return Some(result);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uleb_and_sleb_roundtrip() {
        for v in [0u32, 1, 127, 128, 16383, 16384, u32::MAX / 2, u32::MAX] {
            let mut buf = Vec::new();
            write_uleb128_u32(&mut buf, v);
            let mut pos = 0;
            assert_eq!(read_uleb128_u32(&buf, &mut pos), Some(v));
            assert_eq!(pos, buf.len());

            buf.clear();
            write_fixed_uleb32(&mut buf, v);
            assert_eq!(buf.len(), 5);
            pos = 0;
            assert_eq!(read_uleb128_u32(&buf, &mut pos), Some(v));
            assert_eq!(pos, 5);
        }

        for v in [0i32, 1, -1, 63, 64, -64, -65, i32::MIN, i32::MAX] {
            let mut buf = Vec::new();
            write_sleb128_i32(&mut buf, v);
            let mut pos = 0;
            assert_eq!(read_sleb128_i32(&buf, &mut pos), Some(v));
            assert_eq!(pos, buf.len());

            buf.clear();
            write_fixed_sleb32(&mut buf, v);
            assert_eq!(buf.len(), 5);
            pos = 0;
            assert_eq!(read_sleb128_i32(&buf, &mut pos), Some(v));
            assert_eq!(pos, 5);
        }
    }

    #[test]
    fn uleb64_and_sleb64_extremes() {
        let mut buf = Vec::new();
        write_uleb128_u64(&mut buf, u64::MAX);
        assert_eq!(buf.len(), 10);
        assert_eq!(buf[9], 0x01);

        buf.clear();
        write_sleb128_i64(&mut buf, i64::MIN);
        assert_eq!(buf.len(), 10);
        assert_eq!(buf[9], 0x7F);

        buf.clear();
        write_sleb128_i64(&mut buf, i64::MAX);
        assert_eq!(buf.len(), 10);
        assert_eq!(buf[9], 0x00);
    }
}
