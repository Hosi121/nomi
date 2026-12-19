//! Widen an on-disk IEEE binary16 tensor in the caller's FP32 buffer.
use super::{Error, ModelIo};

pub fn read(io: &mut impl ModelIo, file: u32, offset: u64, out: &mut [f32]) -> Result<(), Error> {
    // Each tile has its own packed prefix in the final FP32 allocation.
    // 32 KiB reads divide Whisper's 384-wide projection matrices exactly.
    const TILE: usize = 16 * 1024;
    let tile = if out.len() >= 2 * TILE && io.planes().parallelism(2, TILE) > 1 {
        TILE
    } else {
        out.len().max(1)
    };
    read_tiles(io, file, offset, out, tile)
}

fn packed(tile: &mut [f32]) -> &mut [u8] {
    let bytes = tile.len() * 2;
    &mut bytemuck::cast_slice_mut(tile)[..bytes]
}

fn read_tiles(
    io: &mut impl ModelIo,
    file: u32,
    mut offset: u64,
    out: &mut [f32],
    width: usize,
) -> Result<(), Error> {
    let mut tiles = out.chunks_mut(width);
    let Some(mut previous) = tiles.next() else {
        return io.read(file, offset, &mut []);
    };
    io.read(file, offset, packed(previous))?;
    for next in tiles {
        offset = offset
            .checked_add((previous.len() * 2) as u64)
            .ok_or(Error::Io)?;
        io.read_while(file, offset, packed(next), &mut || expand(previous))?;
        previous = next;
    }
    expand(previous);
    Ok(())
}

fn expand(out: &mut [f32]) {
    let n = out.len();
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
    use super::{Error, ModelIo};
    use alloc::vec;

    #[test]
    fn tiled_expansion_reads_each_half_once_across_odd_and_even_boundaries() {
        // Start above 4 GiB and include all half-precision bit patterns.
        const START: u64 = (1 << 32) + 7;
        struct Halves(u64);
        impl ModelIo for Halves {
            fn len(&mut self, _: u32) -> Result<u64, Error> {
                unreachable!()
            }
            fn read(&mut self, file: u32, at: u64, dst: &mut [u8]) -> Result<(), Error> {
                assert_eq!((file, at), (5, self.0));
                for pair in dst.chunks_exact_mut(2) {
                    pair.copy_from_slice(&(((self.0 - START) / 2) as u16).to_le_bytes());
                    self.0 += 2;
                }
                Ok(())
            }
            fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<(), Error> {
                unreachable!()
            }
        }
        for width in [255, 16384, 65537] {
            let mut io = Halves(START);
            let mut out = vec![f32::NAN; 65537];
            super::read_tiles(&mut io, 5, START, &mut out, width).unwrap();
            assert_eq!(io.0, START + 2 * out.len() as u64);
            for (i, value) in out.iter().enumerate() {
                assert_eq!(value.to_bits(), super::widen(i as u16));
            }
        }
    }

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
