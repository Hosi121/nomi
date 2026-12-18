//! Check spatial reduction order, both image edges, and packed CHW bands.
use super::{Aligned, check};
use nomi::{
    Image,
    conv::{Conv2d, Layer, SerialPlanes},
};

#[inline(never)]
pub(super) fn run() -> usize {
    const LEN: usize = 2 * 5 * 80 + 8;
    let image = Aligned(core::array::from_fn::<_, LEN, _>(|i| {
        ((i * 137 % 751) as f32 - 386.) / 71.
    }));
    let weights = core::array::from_fn::<_, 36, _>(|i| ((i * 73 % 503) as f32 - 256.) / 97.);
    let mut packed = Aligned([0.; LEN]);
    let mut expected = [0.; LEN];
    let mut actual = Aligned([f32::NAN; LEN]);
    let mut cases = 0;
    for step in 1usize..=2 {
        // Include every strip remainder, the minimum size, and scalar fallbacks.
        // The last stride-two window is clipped only on odd input widths.
        for width in (7 * step..=24 * step).chain([37, 38, 63, 64, 79, 80]) {
            let pixels = width.div_ceil(step);
            for (height, groups) in [(1, 1), (2, 1), (5, 1), (5, 2)] {
                let shape = Conv2d::new(
                    Image {
                        channels: 2,
                        width,
                        height,
                    },
                    2,
                    [3; 2],
                    [step; 2],
                    [1; 2],
                    groups,
                )
                .unwrap();
                let filter = &weights[..shape.weight_elements()];
                let layer = Layer::fp32(shape, filter, &[0.2137, -0.4311], false).unwrap();
                let offset = cases % 4;
                let src = &image.0[offset..][..2 * width * height];
                let rows = shape.output().height;
                let reference = &mut expected[..2 * rows * pixels];
                layer.run_reference(src, reference).unwrap();
                for band in core::iter::once(0..rows).chain((0..rows).map(|y| y..y + 1)) {
                    let input = shape.input_rows(band.clone()).unwrap();
                    let span = input.len() * width;
                    let start = input.start * width;
                    let at = cases % 4;
                    let data = &mut packed.0[at..][..2 * span];
                    for (dst, plane) in data
                        .chunks_exact_mut(span)
                        .zip(src.chunks_exact(height * width))
                    {
                        dst.copy_from_slice(&plane[start..][..span]);
                    }
                    actual.0.fill(f32::NAN);
                    let size = band.len() * pixels;
                    let output = &mut actual.0[at..][..2 * size];
                    layer
                        .run_band_scheduled(data, band.clone(), output, &SerialPlanes)
                        .unwrap();
                    for (i, &v) in actual.0.iter().enumerate() {
                        let value = if (at..at + 2 * size).contains(&i) {
                            let j = i - at;
                            reference[(j / size * rows + band.start) * pixels + j % size]
                        } else {
                            f32::NAN
                        };
                        check(c"spatial", cases, i, value, v);
                    }
                    cases += 1;
                }
            }
        }
    }
    #[cfg(any(target_arch = "xtensa", target_arch = "riscv32"))]
    rejected();
    cases + grouped()
}

#[cfg(any(target_arch = "xtensa", target_arch = "riscv32"))]
fn rejected() {
    // Fail before any stores even if the first output row would fit.
    let src = [1.; 3 * 16];
    let mut out = [17.; 32];
    for (width, height, step, weights) in [
        (16, 3, 2, 9),
        (16, 3, 1, 8),
        (16, 3, 0, 9),
        (16, usize::MAX, 1, 9),
        (usize::MAX, 3, 2, 9),
        (14, 3, 2, 9),
    ] {
        let layer = nomi_esp_kernels::Spatial3 {
            input: &src,
            weights: &src[..weights],
            width,
            height,
            step,
        };
        assert!(!layer.add(&mut out, false));
        #[cfg(target_arch = "riscv32")]
        assert!(!layer.add_pair(&mut out, false));
        assert_eq!(out, [17.; 32]);
    }
}

// A pair starting in a later group must see that group's input planes.
// Odd output counts within a group exercise the independent-plane fallback.
#[inline(never)]
fn grouped() -> usize {
    let data: [f32; 4 * 3 * 40] = core::array::from_fn(|i| ((i * 117 % 607) as f32 - 303.) / 187.);
    let weights: [f32; 8 * 2 * 9] = core::array::from_fn(|i| ((i * 37 % 241) as f32 - 148.) / 113.);
    let bias: [f32; 8] = core::array::from_fn(|i| (i as f32 - 3.5) / 7.);
    let mut reference = [0.; 8 * 3 * 40];
    let mut actual = [0.; 8 * 3 * 40];
    let mut count = 0;
    for width in [16, 17, 23, 24, 31, 32, 35, 36, 37, 38, 39, 40] {
        let input = Image {
            channels: 4,
            height: 3,
            width,
        };
        for step in [1, 2] {
            for channels in [4, 6, 8] {
                let shape = Conv2d::new(input, channels, [3; 2], [step; 2], [1; 2], 2).unwrap();
                let layer = Layer::fp32(
                    shape,
                    &weights[..shape.weight_elements()],
                    &bias[..channels],
                    channels == 4,
                )
                .unwrap();
                let n = shape.output().elements().unwrap();
                let src = &data[..input.elements().unwrap()];
                layer.run_reference(src, &mut reference[..n]).unwrap();
                layer
                    .run_scheduled(src, &mut actual[..n], &SerialPlanes)
                    .unwrap();
                for i in 0..n {
                    check(c"grouped", count, i, reference[i], actual[i]);
                }
                count += 1;
            }
        }
    }
    count
}
