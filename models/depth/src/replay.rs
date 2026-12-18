//! Compare two pairs of Depth kernels on trained intermediate activations.
//! Every invocation checks the optimized result against a dense calculation
//! before the runner publishes a single stream for the external verifier.
use super::{Error, FeatureValues, Image, Model, ModelIo, Result, gelu, head::Filter};

/// The input follows the 8 MiB streaming layout of a 518×518 Depth request.
pub const BANDS: [usize; 4] = [0, 112, 296, 512];
pub const MAGIC: &[u8; 8] = b"NDRPLY01";
const SIDE: usize = 518;
const ROWS: usize = 8;
const TILE: usize = 32 * 1536;
const LAYERS: usize = 12;
const MODEL_BYTES: u64 = 8 + 4 * (32 + 32 * 32 * 9);

fn band(first: usize) -> (core::ops::Range<usize>, usize) {
    let end = (first + ROWS).min(SIDE);
    let rows = (end + 1).min(SIDE) - first.saturating_sub(1);
    (first..end, 32 * SIDE * rows)
}

fn input_bytes() -> u64 {
    4 * (TILE * LAYERS + BANDS.iter().map(|&y| band(y).1).sum::<usize>()) as u64
}

fn read(io: &mut impl ModelIo, at: &mut u64, count: usize) -> Result<FeatureValues> {
    let mut input = FeatureValues::zeros(count)?;
    let bytes = bytemuck::cast_slice_mut(&mut input);
    io.read(1, *at, bytes)?;
    *at += bytes.len() as u64;
    Ok(input)
}

fn verify(io: &mut impl ModelIo, at: &mut u64, expected: &[f32], actual: &[f32]) -> Result<()> {
    io.phase(c"check");
    let bytes = bytemuck::cast_slice(actual);
    if bytes != bytemuck::cast_slice::<f32, u8>(expected) {
        return Err(Error::Format);
    }
    io.phase(c"output");
    io.write(2, *at, bytes)?;
    *at += bytes.len() as u64;
    Ok(())
}

/// Replay a fixture created by the host record_depth example. All buffers
/// are bounded by the fixed layout, independent of file contents.
pub fn run(io: &mut impl ModelIo) -> Result<()> {
    if cfg!(target_endian = "big") || io.len(0)? != MODEL_BYTES || io.len(1)? != input_bytes() {
        return Err(Error::Format);
    }
    let mut magic = [0; 8];
    io.read(0, 0, &mut magic)?;
    if &magic != MAGIC {
        return Err(Error::Format);
    }
    let (mut src, mut dst) = (0, 0);
    for _ in 0..LAYERS {
        io.phase(c"input");
        let mut actual = read(io, &mut src, TILE)?;
        let mut expected = FeatureValues::zeros(TILE)?;
        expected.copy_from_slice(&actual);
        io.phase(c"gelu_libm");
        io.planes()
            .for_ranges(&mut expected, TILE * 16, &mut || {}, &|_, chunk| {
                for v in chunk {
                    *v *= 0.5 * (1. + libm::erff(*v * core::f32::consts::FRAC_1_SQRT_2));
                }
            });
        io.phase(c"gelu");
        gelu(io, &mut actual);
        verify(io, &mut dst, &expected, &actual)?;
    }
    io.phase(c"input");
    let image = Image {
        width: SIDE,
        height: SIDE,
        channels: 32,
    };
    let mut model = Model {
        io,
        pos: 8,
        end: MODEL_BYTES,
    };
    let predict = Filter::read(&mut model, 32, 32, 3)?;
    if model.pos != MODEL_BYTES {
        return Err(Error::Format);
    }
    for first in BANDS {
        io.phase(c"input");
        let (rows, count) = band(first);
        let input = read(io, &mut src, count)?;
        let mut expected = FeatureValues::zeros(rows.len() * SIDE * 32)?;
        let mut actual = FeatureValues::zeros(expected.len())?;
        io.phase(c"predict_dense");
        predict.run_band(io, image, rows.clone(), &input, &mut expected)?;
        for v in expected.iter_mut() {
            *v = v.max(0.);
        }
        // A probe must flag an unavailable candidate, even if a normal
        // inference could transparently fall back to dense convolution.
        io.phase(c"predict");
        {
            let layer = predict.layer(image)?;
            let plan = layer.relu_band(&input, rows).ok_or(Error::Shape)?;
            let mut scratch = FeatureValues::zeros(plan.scratch_elements())?;
            plan.run(&mut actual, &mut scratch, io.planes())
                .map_err(|_| Error::Shape)?;
        }
        verify(io, &mut dst, &expected, &actual)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Invalid(u64, u64);
    impl ModelIo for Invalid {
        fn len(&mut self, file: u32) -> Result<u64> {
            Ok(if file == 0 { self.0 } else { self.1 })
        }
        fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<()> {
            assert_eq!((file, offset, out.len()), (0, 0, 8));
            out.copy_from_slice(b"NDRPLY02");
            Ok(())
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
            panic!("invalid replays must not publish output");
        }
    }
    #[test]
    fn replay_rejects_bad_lengths_versions_and_single_bit_errors() {
        assert_eq!(input_bytes(), 4_746_240);
        for (model, data) in [
            (MODEL_BYTES - 4, input_bytes()),
            (MODEL_BYTES, input_bytes() + 4),
            (MODEL_BYTES, input_bytes()),
        ] {
            assert_eq!(run(&mut Invalid(model, data)), Err(Error::Format));
        }
        let mut offset = 0;
        assert_eq!(
            verify(&mut Invalid(0, 0), &mut offset, &[0.], &[-0.]),
            Err(Error::Format)
        );
        assert_eq!(offset, 0);
    }
}
