//! Final transpose-convolution phases, learned mask coefficients and output interpolation.
use super::{
    Error, ModelIo, Result, filled,
    layers::{Features, cubic_axis},
};
use nomi::{
    Image,
    conv::{Conv2d, Layer, PlaneExecutor},
};

pub(super) fn shuffle_phases(values: &mut [f32], grid: usize, scratch: &mut [f32]) {
    scratch.copy_from_slice(values);
    for (y, row) in values.chunks_exact_mut(2 * grid).enumerate() {
        for (x, pixel) in row.iter_mut().enumerate() {
            let phase = (y % 2) * 2 + x % 2;
            *pixel = scratch[(phase * grid + y / 2) * grid + x / 2];
        }
    }
}

pub(super) struct Masks {
    pub scores: [f32; 3],
    pub low: Features,
}

// Each final output channel has four independent transpose-convolution
// phases. Apply GELU in FP32 and accumulate the three masks in increasing
// channel order without retaining the complete 32-channel upsampled image.
pub(super) fn mask_logits(
    executor: &dyn PlaneExecutor,
    input: &Features,
    grid: usize,
    bias: &[f32],
    weights: &[f32],
    vectors: [&Features; 3],
) -> Result<Features> {
    const GROUP: usize = 4;
    let n = input.positions;
    let shape = Conv2d::new(
        Image {
            channels: 64,
            height: 1,
            width: n,
        },
        4 * GROUP,
        [1; 2],
        [1; 2],
        [0; 2],
        1,
    )
    .map_err(|_| Error::Shape)?;
    let mut phases = Features::zeros(4 * GROUP, n)?;
    let mut masks = Features::zeros(3, 4 * n)?;
    let (first, rest) = masks.values.split_at_mut(4 * n);
    let (second, third) = rest.split_at_mut(4 * n);
    for start in (0..32).step_by(GROUP) {
        let rows = start * 4..(start + GROUP) * 4;
        let layer = Layer::fp32(
            shape,
            &weights[rows.start * 64..rows.end * 64],
            &bias[rows],
            false,
        )
        .map_err(|_| Error::Shape)?;
        layer
            .run_scheduled(&input.values, &mut phases.values, executor)
            .map_err(|_| Error::Shape)?;
        phases.gelu(executor);
        for (j, channel) in phases.values.chunks_exact(4 * n).enumerate() {
            let [a, b, c] = vectors.map(|v| v.values[start + j]);
            for (((u, v), w), &pixel) in first
                .iter_mut()
                .zip(&mut *second)
                .zip(&mut *third)
                .zip(channel)
            {
                *u += a * pixel;
                *v += b * pixel;
                *w += c * pixel;
            }
        }
    }
    // The mask dot products are independent per pixel. Work in contiguous
    // phase order and shuffle only the three completed mask planes.
    for dest in masks.values.chunks_exact_mut(4 * n) {
        shuffle_phases(dest, grid, &mut phases.values[..4 * n]);
    }
    Ok(masks)
}

impl Masks {
    pub fn write(
        &self,
        io: &mut impl ModelIo,
        offset: u64,
        grid: usize,
        w: usize,
        h: usize,
    ) -> Result<()> {
        io.write(2, offset, bytemuck::cast_slice(&self.scores))?;
        let bytes = (w * h).div_ceil(8);
        let mut packed = filled(bytes, 0u8)?;
        let low = grid * 4;
        // Four consecutive source rows feed every bicubic output row, even
        // at clamped borders. Cache horizontal interpolation by source row;
        // each vertical sum retains the four terms in the original order.
        let tile = w.min(256);
        let mut xs = filled(tile, [(0usize, 0f32); 4])?;
        let mut horizontal = filled(4 * tile, 0f32)?;
        for (c, logits) in self.low.values.chunks_exact(low * low).enumerate() {
            packed.fill(0);
            for first in (0..w).step_by(tile) {
                let cols = (w - first).min(tile);
                for (x, taps) in xs[..cols].iter_mut().enumerate() {
                    *taps = cubic_axis(first + x, low, w);
                }
                let mut cached = [usize::MAX; 4];
                for y in 0..h {
                    let ys = cubic_axis(y, low, h);
                    for &(iy, _) in &ys {
                        let slot = iy % 4;
                        if cached[slot] == iy {
                            continue;
                        }
                        let source = &logits[iy * low..][..low];
                        let row = &mut horizontal[slot * tile..][..cols];
                        for (dst, taps) in row.iter_mut().zip(&xs) {
                            let mut sum = 0.;
                            for &(ix, weight) in taps {
                                sum += source[ix] * weight;
                            }
                            *dst = sum;
                        }
                        cached[slot] = iy;
                    }
                    let rows =
                        ys.map(|(iy, weight)| (&horizontal[(iy % 4) * tile..][..cols], weight));
                    for x in 0..cols {
                        let mut value = 0.;
                        for (row, weight) in &rows {
                            value += row[x] * weight;
                        }
                        if value >= 0. {
                            let i = y * w + first + x;
                            packed[i / 8] |= 1 << (i % 8);
                        }
                    }
                }
            }
            io.write(2, offset + 12 + c as u64 * bytes as u64, &packed)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    #[test]
    fn tiled_masks_match_direct_bicubic_at_clamped_edges_and_byte_boundaries() {
        #[derive(Default)]
        struct Output(Vec<u8>);
        impl ModelIo for Output {
            fn len(&mut self, _file: u32) -> Result<u64> {
                Err(Error::Io)
            }
            fn read(&mut self, _file: u32, _at: u64, _out: &mut [u8]) -> Result<()> {
                Err(Error::Io)
            }
            fn write(&mut self, file: u32, at: u64, data: &[u8]) -> Result<()> {
                assert_eq!(file, 2);
                assert_eq!(at, self.0.len() as u64);
                self.0.extend_from_slice(data);
                Ok(())
            }
        }
        for (grid, w, h) in [
            (1, 1, 1),
            (2, 3, 29),
            (16, 17, 5),
            (16, 263, 19),
            (3, 527, 97),
        ] {
            let side = grid * 4;
            let mut low = Features::zeros(3, side * side).unwrap();
            for (i, v) in low.values.iter_mut().enumerate() {
                *v = ((i * 31 % 17) as f32 - 8.) / 8.;
            }
            let masks = Masks {
                scores: [0., -0.5, 1.],
                low,
            };
            let mut actual = Output::default();
            masks.write(&mut actual, 0, grid, w, h).unwrap();
            let n = (w * h).div_ceil(8);
            let mut packed = filled(3 * n, 0u8).unwrap();
            for (c, src) in masks.low.values.chunks_exact(side * side).enumerate() {
                for y in 0..h {
                    for x in 0..w {
                        let result = crate::layers::cubic(
                            &cubic_axis(x, side, w),
                            &cubic_axis(y, side, h),
                            |iy, ix| src[iy * side + ix],
                        );
                        if result >= 0. {
                            let bit = y * w + x;
                            packed[c * n + bit / 8] |= 1 << (bit % 8);
                        }
                    }
                }
            }
            assert_eq!(
                actual.0[..12],
                *bytemuck::cast_slice::<f32, u8>(&masks.scores)
            );
            assert_eq!(actual.0[12..], packed);
        }
    }

    #[test]
    fn accumulated_phases_match_materialized_upsampling_bits() {
        let value = |i: usize| ((i * 37 % 101) as f32 - 50.) / 49.;
        let bias: Vec<_> = (0..128).map(value).collect();
        let weights: Vec<_> = (0..128 * 64).map(|i| value(i + 33)).collect();
        let vectors: [Features; 3] = core::array::from_fn(|i| {
            let mut f = Features::zeros(32, 1).unwrap();
            for (j, x) in f.values.iter_mut().enumerate() {
                *x = value(i * 32 + j + 6);
            }
            f
        });
        for grid in [1, 3, 8, 9] {
            let n = grid * grid;
            let mut input = Features::zeros(64, n).unwrap();
            for (i, x) in input.values.iter_mut().enumerate() {
                *x = value(i + 11);
            }
            let actual = mask_logits(
                &nomi::conv::SerialPlanes,
                &input,
                grid,
                &bias,
                &weights,
                [&vectors[0], &vectors[1], &vectors[2]],
            )
            .unwrap();
            let mut full = Features::zeros(128, n).unwrap();
            let shape = Conv2d::new(
                Image {
                    channels: 64,
                    height: 1,
                    width: n,
                },
                128,
                [1; 2],
                [1; 2],
                [0; 2],
                1,
            )
            .unwrap();
            Layer::fp32(shape, &weights, &bias, false)
                .unwrap()
                .run_scheduled(&input.values, &mut full.values, &nomi::conv::SerialPlanes)
                .unwrap();
            full.gelu(&nomi::conv::SerialPlanes);
            let side = grid * 2;
            for (i, head) in vectors.iter().enumerate() {
                for y in 0..side {
                    for x in 0..side {
                        let phase = (y % 2) * 2 + x % 2;
                        let pos = (y / 2) * grid + x / 2;
                        let mut expected = 0.;
                        for c in 0..32 {
                            expected += head.values[c] * full.values[(4 * c + phase) * n + pos];
                        }
                        assert_eq!(
                            actual.values[i * 4 * n + y * side + x].to_bits(),
                            expected.to_bits()
                        );
                    }
                }
            }
        }
    }
}
