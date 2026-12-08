//! Pack adjacent DPT 3x3 receptive fields for the existing pointwise FP32 kernel.
use super::{Error, FeatureValues, Image, ModelIo, Result, conv};
use core::ops::Range;

// Limit the patch buffer to 252 KiB for a 64-channel map. Both cores share it.
const PIXELS: usize = 112;

pub(super) fn band(
    io: &impl ModelIo,
    image: Image,
    rows: Range<usize>,
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    output: &mut [f32],
) -> Result<()> {
    let w = image.width;
    let n = rows.len() * w;
    let first_row = rows.start.saturating_sub(1);
    let input_height = (rows.end + 1).min(image.height) - first_row;
    let plane = input_height * w;
    let capacity = n.min(PIXELS).next_multiple_of(8);
    let mut patches = FeatureValues::zeros(image.channels * 9 * capacity)?;
    let mut result = FeatureValues::zeros(bias.len() * capacity)?;
    for first in (0..n).step_by(PIXELS) {
        let count = (n - first).min(PIXELS);
        let pitch = count.next_multiple_of(8);
        let patch = &mut patches[..image.channels * 9 * pitch];
        for (src, taps) in input
            .chunks_exact(plane)
            .zip(patch.chunks_exact_mut(9 * pitch))
        {
            for (tap, dst) in taps.chunks_exact_mut(pitch).enumerate() {
                let (dy, dx) = (tap / 3, tap % 3);
                let mut col = 0;
                while col < count {
                    let pos = first + col;
                    let x = pos % w;
                    let y = rows.start + pos / w + dy;
                    let width = (count - col).min(w - x);
                    let dst = &mut dst[col..][..width];
                    if y == 0 || y > image.height {
                        dst.fill(0.);
                    } else {
                        let lo = 1usize.saturating_sub(x + dx).min(width);
                        let hi = (w + 1).saturating_sub(x + dx).min(width);
                        dst[..lo].fill(0.);
                        dst[hi..].fill(0.);
                        if lo < hi {
                            let start = (y - 1 - first_row) * w + x + dx + lo - 1;
                            dst[lo..hi].copy_from_slice(&src[start..][..hi - lo]);
                        }
                    }
                    col += width;
                }
            }
        }
        let point = Image {
            channels: image.channels * 9,
            height: 1,
            width: pitch,
        };
        let shape = conv::Conv2d::new(point, bias.len(), [1; 2], [1; 2], [0; 2], 1)
            .map_err(|_| Error::Shape)?;
        let result = &mut result[..bias.len() * pitch];
        conv::Layer::fp32(shape, weights, bias, false)
            .and_then(|l| l.run_scheduled(patch, result, io.planes()))
            .map_err(|_| Error::Shape)?;
        for (dst, src) in output.chunks_exact_mut(n).zip(result.chunks_exact(pitch)) {
            dst[first..][..count].copy_from_slice(&src[..count]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_spatial_strips_match_dense_with_top_bottom_and_interior_halos() {
        if conv::POINTWISE_FMA {
            return; // The DPT direct spatial path is selected in this configuration.
        }
        let image = Image {
            channels: 5,
            height: 9,
            width: 37,
        };
        let shape = conv::Conv2d::new(image, 7, [3; 2], [1; 2], [1; 2], 1).unwrap();
        let values = |n: usize| -> alloc::vec::Vec<f32> {
            (0..n)
                .map(|i| ((i * 73 % 811) as f32 - 330.) / 91.)
                .collect()
        };
        let input = values(image.elements().unwrap());
        let weights = values(5 * 7 * 9);
        let bias = values(7);
        let dense = conv::Layer::fp32(shape, &weights, &bias, false).unwrap();
        for rows in [0..4, 3..7, 7..9] {
            let needed = shape.input_rows(rows.clone()).unwrap();
            let data: alloc::vec::Vec<_> = input
                .chunks_exact(image.width * image.height)
                .flat_map(|p| {
                    p[needed.start * image.width..needed.end * image.width]
                        .iter()
                        .copied()
                })
                .collect();
            let mut expect = alloc::vec![0.;7*rows.len()*image.width];
            dense
                .run_band_scheduled(
                    &data,
                    rows.clone(),
                    &mut expect,
                    super::super::TestIo(8 << 20).planes(),
                )
                .unwrap();
            let mut actual = alloc::vec![0.;expect.len()];
            band(
                &super::super::TestIo(8 << 20),
                image,
                rows,
                &data,
                &weights,
                &bias,
                &mut actual,
            )
            .unwrap();
            assert_eq!(expect, actual);
        }
    }
}
