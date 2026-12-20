//! The repeated decoder matrices in NWHISP05 have |w| < 2. Their
//! binary16 encodings never use bit 14. Move the sign into that bit
//! and concatenate the resulting 15-bit codes, low bits first.
use super::{Error, ModelIo};
use nomi_model_io::binary16::widen;

pub(crate) const VALUES: usize = 1 << 15;

/// Audio K and V are projected only once, using the ordinary encoding.
pub(super) fn matrix(name: &str) -> bool {
    let Some((_, suffix)) = name
        .strip_prefix("decoder.blocks.")
        .and_then(|s| s.split_once('.'))
    else {
        return false;
    };
    matches!(
        suffix,
        "attn.key.weight"
            | "attn.query.weight"
            | "attn.value.weight"
            | "attn.out.weight"
            | "cross_attn.query.weight"
            | "cross_attn.out.weight"
            | "mlp.0.weight"
            | "mlp.2.weight"
    )
}

#[inline]
pub(crate) fn bits(code: u16) -> u16 {
    (code & 0x3fff) | ((code & 0x4000) << 1)
}

/// One 16-value group spans exactly 15 words. Keep the shifts constant
/// so the projection can use each index without a second weight buffer.
#[inline(always)]
pub(crate) fn visit(words: &[u16; 15], mut term: impl FnMut(usize, u16)) {
    term(0, words[0] & 0x7fff);
    macro_rules! interior {
        ($($i:literal),*) => {
            $(term($i,((words[$i-1]>>(16-$i))|(words[$i]<<$i))&0x7fff);)*
        }
    }
    interior!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    term(15, words[14] >> 1);
}

// General matrix reads, including the separate fused-convolution build.
// Decoder rows have 384 or 1536 entries and always contain complete groups.
pub(super) fn read(
    io: &mut impl ModelIo,
    start: u64,
    first: usize,
    out: &mut [f32],
) -> Result<(), Error> {
    if !first.is_multiple_of(16) || !out.len().is_multiple_of(16) {
        return Err(Error::Shape);
    }
    let offset = start + (first / 16 * 30) as u64;
    // Store the shorter input at the end. The decoded prefix can never
    // overlap an unread group, including in the last partial tile.
    let bytes = out.len() / 16 * 30;
    let data: &mut [u8] = bytemuck::cast_slice_mut(out);
    let begin = data.len() - bytes;
    io.read(0, offset, &mut data[begin..])?;
    for i in 0..out.len() / 16 {
        let data: &[u16] = bytemuck::cast_slice(out);
        let raw: [u16; 15] = data[begin / 2 + i * 15..][..15].try_into().unwrap();
        let row = &mut out[i * 16..][..16];
        visit(&raw, |j, v| row[j] = f32::from_bits(widen(bits(v))));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn push(codes: &[u16], data: &mut alloc::vec::Vec<u8>) {
    // Independent, bit-by-bit packing reference.
    let mut word = 0u8;
    let mut bit = 0;
    for &code in codes {
        for j in 0..15 {
            word |= (((code >> j) & 1) as u8) << bit;
            bit += 1;
            if bit == 8 {
                data.push(word);
                word = 0;
                bit = 0;
            }
        }
    }
    assert_eq!(bit, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_io::Memory;
    use alloc::{vec, vec::Vec};

    #[test]
    fn all_codes_survive_large_and_partial_row_reads() {
        let mut io = Memory {
            files: core::array::from_fn(|_| Vec::new()),
        };
        let codes: Vec<_> = (0..VALUES).map(|v| ((v * 15517) & 0x7fff) as u16).collect();
        let expected: Vec<_> = codes
            .iter()
            .map(|&x| {
                let raw = if x >= 0x4000 { x + 0x4000 } else { x };
                widen(raw)
            })
            .collect();
        io.files[0].resize(7, 0);
        push(&codes, &mut io.files[0]);
        let mut out = vec![f32::NAN; VALUES + 1];
        for (first, n) in [(0, VALUES), (16, 16), (384, 1536), (VALUES - 384, 384)] {
            out[n] = 123.;
            read(&mut io, 7, first, &mut out[..n]).unwrap();
            for (x, &raw) in out[..n].iter().zip(&expected[first..]) {
                assert_eq!(x.to_bits(), raw);
            }
            assert_eq!(out[n], 123.);
        }
        assert!(matches!(
            read(&mut io, 7, 1, &mut out[..16]),
            Err(Error::Shape)
        ));
        assert!(matches!(
            read(&mut io, 7, 0, &mut out[..15]),
            Err(Error::Shape)
        ));
    }

    #[test]
    fn pack_only_repeated_decoder_matrices() {
        for name in [
            "decoder.blocks.0.attn.query.weight",
            "decoder.blocks.3.cross_attn.out.weight",
            "decoder.blocks.2.mlp.2.weight",
        ] {
            assert!(matrix(name));
        }
        for name in [
            "encoder.blocks.0.attn.query.weight",
            "decoder.blocks.0.cross_attn.key.weight",
            "decoder.blocks.0.cross_attn.value.weight",
            "decoder.token_embedding.weight",
            "decoder.blocks.0.mlp.0.bias",
        ] {
            assert!(!matrix(name));
        }
    }
}
