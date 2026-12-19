use super::{Error, Image, PlaneExecutor};
use core::ops::Range;

/// Pack a strip of stride-one 3×3 patches for a planar FP32 projection.
/// `input` is the CHW band including one halo row on either side where
/// available. `first` counts pixels from the start of the output band.
/// Each plane of `patch` holds `pitch` consecutive pixels, in channel
/// then kernel-row then kernel-column order. Image borders and any unused
/// positions in the final strip are zero padded.
pub fn pack_3x3(
    image: Image,
    rows: Range<usize>,
    input: &[f32],
    first: usize,
    pitch: usize,
    patch: &mut [f32],
    executor: &dyn PlaneExecutor,
) -> Result<(), Error> {
    image.elements()?;
    if rows.is_empty() || rows.end > image.height || pitch == 0 {
        return Err(Error::InvalidShape);
    }
    let w = image.width;
    let n = rows.len() * w;
    let first_row = rows.start.saturating_sub(1);
    let plane = (rows.end.saturating_add(1).min(image.height) - first_row) * w;
    let taps = pitch.checked_mul(9).ok_or(Error::SizeOverflow)?;
    if first >= n
        || plane * image.channels != input.len()
        || taps.checked_mul(image.channels) != Some(patch.len())
    {
        return Err(Error::Length);
    }
    let count = (n - first).min(pitch);
    // One independent plane per channel. Count both the load and
    // the store per tap when estimating work for the second core.
    executor.for_each(
        patch,
        taps,
        taps.saturating_mul(2),
        &mut || {},
        &|channel, taps| {
            let src = &input[channel * plane..][..plane];
            if count < pitch {
                for tap in taps.chunks_exact_mut(pitch) {
                    tap[count..].fill(0.);
                }
            }
            let mut col = 0;
            while col < count {
                let pos = first + col;
                let x = pos % w;
                let top = rows.start + pos / w;
                let width = (count - col).min(w - x);
                // Clip the three neighboring spans once per scanline.
                for (dy, line) in taps.chunks_exact_mut(3 * pitch).enumerate() {
                    let y = top.wrapping_add(dy);
                    let (left, rest) = line.split_at_mut(pitch);
                    let (middle, right) = rest.split_at_mut(pitch);
                    let left = &mut left[col..][..width];
                    let middle = &mut middle[col..][..width];
                    let right = &mut right[col..][..width];
                    if y == 0 || y > image.height {
                        left.fill(0.);
                        middle.fill(0.);
                        right.fill(0.);
                    } else {
                        let from = &src[(y - 1 - first_row) * w..][..w];
                        let lo = usize::from(x == 0);
                        let hi = width - usize::from(x + width == w);
                        left[0] = 0.;
                        right[width - 1] = 0.;
                        left[lo..].copy_from_slice(&from[x + lo - 1..x + width - 1]);
                        middle.copy_from_slice(&from[x..x + width]);
                        right[..hi].copy_from_slice(&from[x + 1..x + 1 + hi]);
                    }
                }
                col += width;
            }
        },
    );
    Ok(())
}

impl<'a> super::Layer<'a, super::Fp32<'a>> {
    /// Run a CHW output band, reusing idle staging memory for strips of
    /// ordered 3×3 patches. Other shapes or short scratch use the direct
    /// kernel. No allocation is made and no scratch contents are required.
    pub fn run_band_with_scratch(
        &self,
        input: &[f32],
        rows: Range<usize>,
        output: &mut [f32],
        scratch: &mut [f32],
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        let s = self.shape;
        // Adding missing border terms as 0*w must not create a NaN or
        // change the sign of a -0 bias. P4 already pairs adjacent filters.
        let direct = |out: &mut [f32]| self.run_band_scheduled(input, rows.clone(), out, executor);
        if cfg!(target_arch = "riscv32")
            || super::POINTWISE_FMA
            || s.kernel != [3; 2]
            || s.padding != [1; 2]
            || s.stride != [1; 2]
            || s.groups != 1
            || s.input.width < 32
            || s.output.channels < 32
        {
            return direct(output);
        }
        let taps = s.input.channels * 9;
        let pitch = (scratch.len() / taps).min(112) / 8 * 8;
        if pitch < 16
            || self
                .math
                .bias
                .iter()
                .any(|x| x.to_bits() == (-0.0f32).to_bits())
            || self.weights.iter().any(|x| !x.is_finite())
        {
            return direct(output);
        }
        let needed = s.input_rows(rows.clone())?;
        let pixels = rows.len() * s.output.width;
        if input.len() != needed.len() * s.input.width * s.input.channels
            || output.len() != pixels * s.output.channels
        {
            return Err(Error::Length);
        }
        let patches = &mut scratch[..pitch * taps];
        for first in (0..pixels).step_by(pitch) {
            pack_3x3(
                s.input,
                rows.clone(),
                input,
                first,
                pitch,
                patches,
                executor,
            )?;
            let count = (pixels - first).min(pitch);
            executor.for_each(output, pixels, count * taps, &mut || {}, &|c, dst| {
                let out = &mut dst[first..][..count];
                out.fill(self.math.bias[c]);
                super::add_pointwise_range(out, &self.weights[c * taps..][..taps], patches, pitch);
                if self.math.use_silu {
                    for x in out {
                        *x = super::silu(*x);
                    }
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use self::std::vec;
    use self::std::vec::Vec;
    use super::super::{Conv2d, Image, Layer, POINTWISE_FMA, SerialPlanes};

    #[test]
    fn scanline_storage_can_be_reused_between_read_and_write() {
        let series = |n: usize| {
            (0..n)
                .map(|i| ((i * 29 + 11) % 67) as f32 / 33. - 1.)
                .collect::<Vec<_>>()
        };
        for width in [32, 37, 80, 160] {
            let image = Image {
                channels: 5,
                height: 11,
                width,
            };
            let shape = Conv2d::new(image, 32, [3; 2], [1; 2], [1; 2], 1).unwrap();
            let weights = series(shape.weight_elements());
            let bias = series(32);
            for rows in [0..3, 2..9, 9..11] {
                let x = series(shape.input_rows(rows.clone()).unwrap().len() * 5 * width);
                let layer = Layer::fp32(shape, &weights, &bias, rows.end == 11).unwrap();
                let mut expected = vec![0.; rows.len() * width * 32];
                layer
                    .run_band_scheduled(&x, rows.clone(), &mut expected, &SerialPlanes)
                    .unwrap();
                for cap in [0, 15, 21, 111, 156] {
                    let mut scratch = vec![f32::NAN; 5 * 9 * cap];
                    let mut result = vec![f32::NAN; expected.len()];
                    layer
                        .run_band_with_scratch(
                            &x,
                            rows.clone(),
                            &mut result,
                            &mut scratch,
                            &SerialPlanes,
                        )
                        .unwrap();
                    assert!(
                        result
                            .iter()
                            .zip(&expected)
                            .all(|(v, w)| v.to_bits() == w.to_bits())
                    );
                    if !POINTWISE_FMA && !cfg!(target_arch = "riscv32") && cap >= 16 {
                        assert!(scratch[0].is_finite());
                    }
                }
            }
        }
    }

    #[test]
    fn preserve_negative_zero_and_omit_missing_nonfinite_taps() {
        let shape = Conv2d::new(
            Image {
                channels: 1,
                width: 32,
                height: 1,
            },
            32,
            [3; 2],
            [1; 2],
            [1; 2],
            1,
        )
        .unwrap();
        for (bias, tap) in [(-0.0f32, 1.), (0., f32::INFINITY)] {
            let mut weights = [-1.; 9 * 32];
            weights[0] = tap;
            let mut out = [1.; 32 * 32];
            let mut scratch = [123.; 9 * 32];
            Layer::fp32(shape, &weights, &[bias; 32], false)
                .unwrap()
                .run_band_with_scratch(&[0.; 32], 0..1, &mut out, &mut scratch, &SerialPlanes)
                .unwrap();
            assert!(out.iter().all(|v| v.to_bits() == bias.to_bits()));
            assert_eq!(scratch, [123.; 9 * 32]);
        }
    }
}
