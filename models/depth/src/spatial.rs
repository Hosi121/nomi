//! Pack adjacent DPT 3x3 receptive fields for the existing pointwise FP32 kernel.
use super::{Error, FeatureValues, Image, ModelIo, Result, conv};
use core::ops::Range;

pub(super) fn eligible(image: Image) -> bool {
    // The P4 direct 3x3 kernel reuses each sample across two filters
    // without materializing im2col. S3 still benefits from aligned strips.
    !cfg!(target_arch = "riscv32")
        && !conv::POINTWISE_FMA
        && image.width >= 32
        && image.channels <= 64
}

pub(super) fn band(
    io: &impl ModelIo,
    image: Image,
    rows: Range<usize>,
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    output: &mut [f32],
) -> Result<()> {
    // Both workers share at most 252 KiB of patches. The pitch keeps
    // eight-position S3 and six-position P4 strips off the scalar tail.
    let (pixels, step) = if super::s3_layout(io) {
        (112, 8)
    } else {
        (108, 6)
    };
    let w = image.width;
    let n = rows.len() * w;
    let first_row = rows.start.saturating_sub(1);
    let input_height = (rows.end + 1).min(image.height) - first_row;
    let plane = input_height * w;
    let capacity = n.min(pixels).next_multiple_of(step);
    let mut patches = FeatureValues::zeros(image.channels * 9 * capacity)?;
    let mut result = FeatureValues::zeros(bias.len() * capacity)?;
    for first in (0..n).step_by(pixels) {
        let count = (n - first).min(pixels);
        let pitch = count.next_multiple_of(step);
        let patch = &mut patches[..image.channels * 9 * pitch];
        // One independent plane per channel. Count both the load and
        // the store per tap when estimating work for the second core.
        io.planes().for_each(
            patch,
            9 * pitch,
            18 * pitch,
            &mut || {},
            &|channel, taps| {
                let src = &input[channel * plane..][..plane];
                let mut col = 0;
                while col < count {
                    let pos = first + col;
                    let x = pos % w;
                    let top = rows.start + pos / w;
                    let width = (count - col).min(w - x);
                    // Clip the three neighboring spans once per scanline.
                    for (dy, line) in taps.chunks_exact_mut(3 * pitch).enumerate() {
                        let y = top + dy;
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
        for width in [1, 32, 37, 107, 108, 109, 111, 112, 113, 518] {
            for mib in [8, 32] {
                check_strips(width, mib);
            }
        }
    }

    fn check_strips(width: usize, mib: usize) {
        let image = Image {
            channels: 5,
            height: 9,
            width,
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
                    super::super::TestIo(mib << 20).planes(),
                )
                .unwrap();
            let mut actual = alloc::vec![0.;expect.len()];
            band(
                &super::super::TestIo(mib << 20),
                image,
                rows,
                &data,
                &weights,
                &bias,
                &mut actual,
            )
            .unwrap();
            assert!(
                expect
                    .iter()
                    .zip(actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "width={width}, memory={mib} MiB"
            );
        }
    }
}
