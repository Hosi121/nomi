//! Widen an on-disk IEEE binary16 tensor in the caller's FP32 buffer.
use super::{Error, ModelIo};

pub fn read(io: &mut impl ModelIo, file: u32, offset: u64, out: &mut [f32]) -> Result<(), Error> {
    let n = out.len();
    io.read(file, offset, &mut bytemuck::cast_slice_mut(out)[..n * 2])?;
    // Each packed word contains two little-endian halves. Read it before
    // writing either destination and expand backwards in the same buffer.
    if n % 2 == 1 {
        let word = u32::from_le(out[n / 2].to_bits());
        out[n - 1] = f32::from_bits(widen(word as u16));
    }
    for i in (0..n / 2).rev() {
        let word = u32::from_le(out[i].to_bits());
        out[2 * i + 1] = f32::from_bits(widen((word >> 16) as u16));
        out[2 * i] = f32::from_bits(widen(word as u16));
    }
    Ok(())
}

/// Bit-exact binary16 to binary32, including signed zero and NaN payloads.
pub fn widen(bits: u16) -> u32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let magnitude = u32::from(bits & 0x7fff);
    let value = match magnitude {
        0 => 0,
        1..=0x03ff => {
            // A binary16 subnormal has value magnitude * 2^-24.
            let top = 31 - magnitude.leading_zeros();
            ((103 + top) << 23) | ((magnitude << (23 - top)) & 0x7f_ffff)
        }
        0x7c00.. => 0x7f80_0000 | ((magnitude & 0x03ff) << 13),
        _ => (magnitude << 13) + 0x3800_0000,
    };
    sign | value
}

#[cfg(test)]
mod tests {
    #[test]
    fn half_to_float() {
        for (bits, expected) in [
            (0x0000, 0),
            (0x8000, 0x8000_0000),
            (1, 0x3380_0000),
            (0x8001, 0xb380_0000),
            (0x03ff, 0x387f_c000),
            (0x0400, 0x3880_0000),
            (0x3c00, 0x3f80_0000),
            (0xbc00, 0xbf80_0000),
            (0x7bff, 0x477f_e000),
            (0x7c00, 0x7f80_0000),
            (0xfc00, 0xff80_0000),
            (0x7e01, 0x7fc0_2000),
        ] {
            assert_eq!(super::widen(bits), expected);
        }
    }
}
