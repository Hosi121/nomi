//! Keep the two largest DPT resize/convolution stages in row bands.
use super::{Error, Image, Map, Model, ModelIo, Result, Vec, conv, resize::Bilinear, zeros};
use core::ops::Range;

// Eight output rows amortize dispatch while bounding both 32/64-channel work buffers.
const ROWS: usize = 8;

pub(super) struct Filter {
    weights: Vec<f32>,
    bias: Vec<f32>,
    kernel: usize,
}

impl Filter {
    #[cfg(all(feature = "replay", not(target_os = "none")))]
    pub(super) fn observe(&self, io: &impl ModelIo) -> Result<()> {
        io.observe_f32("bias", &self.bias)?;
        io.observe_f32("weights", &self.weights)
    }

    pub(super) fn read(
        io: &mut Model<impl ModelIo>,
        input: usize,
        output: usize,
        kernel: usize,
    ) -> Result<Self> {
        Self::with_bias(io, input, output, kernel, true)
    }

    pub(super) fn with_bias(
        io: &mut Model<impl ModelIo>,
        input: usize,
        output: usize,
        kernel: usize,
        bias: bool,
    ) -> Result<Self> {
        let bias = if bias {
            io.vector(output)?
        } else {
            zeros(output)?
        };
        Self::load(io, bias, zeros(input * output * kernel * kernel)?, kernel)
    }

    pub(super) fn load(
        io: &mut Model<impl ModelIo>,
        bias: Vec<f32>,
        mut weights: Vec<f32>,
        kernel: usize,
    ) -> Result<Self> {
        for tile in weights.chunks_mut(16 * 1024) {
            let at = io.take(tile.len())?;
            io.read(at, tile)?;
        }
        Ok(Self {
            weights,
            bias,
            kernel,
        })
    }

    pub(super) fn run_band(
        &self,
        io: &impl ModelIo,
        image: Image,
        rows: Range<usize>,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        // ReLU produces many zero terms in the DPT residual blocks.
        // Keep the existing spatial paths if the workspace does not fit.
        if self.kernel == 3
            && self.bias.len() == 64
            && image.width >= 32
            && let Some(plan) = self.layer(image)?.sparse_band(input, rows.clone())
            && let Ok(mut scratch) = super::FeatureValues::zeros(plan.scratch_elements())
        {
            return plan
                .run(output, &mut scratch, io.planes())
                .map_err(|_| Error::Shape);
        }
        if self.kernel == 3 && super::spatial::eligible(image) {
            match super::spatial::band(
                io,
                image,
                rows.clone(),
                input,
                &self.weights,
                &self.bias,
                output,
            ) {
                // Work buffers are allocated before writing any output.
                Err(Error::Memory) => {}
                result => return result,
            }
        }
        self.layer(image)?
            .run_band_scheduled(input, rows, output, io.planes())
            .map_err(|_| Error::Shape)
    }

    // Only the final 3×3 prediction is immediately rectified. In particular,
    // a residual branch must still produce its signed convolution output.
    pub(super) fn run_relu_band(
        &self,
        io: &impl ModelIo,
        image: Image,
        rows: Range<usize>,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        if let Some(plan) = self.layer(image)?.relu_band(input, rows.clone())
            && let Ok(mut scratch) = super::FeatureValues::zeros(plan.scratch_elements())
        {
            return plan
                .run(output, &mut scratch, io.planes())
                .map_err(|_| Error::Shape);
        }
        self.run_band(io, image, rows, input, output)?;
        for v in output {
            *v = v.max(0.);
        }
        Ok(())
    }

    pub(super) fn relu_band(
        &self,
        io: &impl ModelIo,
        full: Image,
        rows: Range<usize>,
        input: &Map,
    ) -> Result<Map> {
        let mut output = Map::new(self.bias.len(), rows.len(), full.width)?;
        self.run_relu_band(io, full, rows, &input.data, &mut output.data)?;
        Ok(output)
    }

    pub(super) fn band(
        &self,
        io: &impl ModelIo,
        full: Image,
        rows: Range<usize>,
        input: &Map,
    ) -> Result<Map> {
        let layer = self.layer(full)?;
        let mut output = Map::new(layer.shape().output().channels, rows.len(), full.width)?;
        self.run_band(io, full, rows, &input.data, &mut output.data)?;
        Ok(output)
    }

    pub(super) fn point(&self, io: &impl ModelIo, input: &Map) -> Result<Map> {
        self.band(io, input.image, 0..input.image.height, input)
    }

    pub(super) fn layer(&self, input: Image) -> Result<conv::Layer<'_, conv::Fp32<'_>>> {
        let s = conv::Conv2d::new(
            input,
            self.bias.len(),
            [self.kernel; 2],
            [1; 2],
            [self.kernel / 2; 2],
            1,
        )
        .map_err(|_| Error::Shape)?;
        conv::Layer::fp32(s, &self.weights, &self.bias, false).map_err(|_| Error::Shape)
    }
}

impl<I: ModelIo> Model<'_, I> {
    pub(super) fn output_head(
        &mut self,
        fused: Map,
        patches_h: usize,
        patches_w: usize,
    ) -> Result<Map> {
        let (h, w) = (fused.image.height * 2, fused.image.width * 2);
        let head = {
            let projection = Filter::read(self, 64, 64, 1)?;
            let reduce = Filter::read(self, 64, 32, 3)?;
            let shape = Image {
                height: h,
                width: w,
                channels: 64,
            };
            let resize = Bilinear::new(&fused, h, w)?;
            let mut input = zeros(64 * (ROWS + 2).min(h) * w)?;
            let mut projected = zeros(input.len())?;
            let mut strip = zeros(32 * ROWS.min(h) * w)?;
            let mut head = Map::new(32, h, w)?;
            for y in (0..h).step_by(ROWS) {
                let rows = y..(y + ROWS).min(h);
                let needed = reduce
                    .layer(shape)?
                    .shape()
                    .input_rows(rows.clone())
                    .map_err(|_| Error::Shape)?;
                let n = needed.len() * w * 64;
                resize.fill_band(self.io, &fused, 0, needed.clone(), &mut input[..n]);
                projection
                    .layer(Image {
                        height: needed.len(),
                        ..shape
                    })?
                    .run_scheduled(&input[..n], &mut projected[..n], self.io.planes())
                    .map_err(|_| Error::Shape)?;
                let plane = rows.len() * w;
                let band = &mut strip[..32 * plane];
                reduce.run_band(self.io, shape, rows, &projected[..n], band)?;
                for (dst, src) in head
                    .data
                    .chunks_exact_mut(h * w)
                    .zip(band.chunks_exact(plane))
                {
                    dst[y * w..][..plane].copy_from_slice(src);
                }
            }
            head
        };
        drop(fused);

        let (h, w) = (patches_h * super::PATCH, patches_w * super::PATCH);
        let shape = Image {
            height: h,
            width: w,
            channels: 32,
        };
        let predict = Filter::read(self, 32, 32, 3)?;
        let project = Filter::read(self, 32, 1, 1)?;
        let resize = Bilinear::new(&head, h, w)?;
        let mut input = zeros(32 * (ROWS + 2).min(h) * w)?;
        let mut hidden = zeros(32 * ROWS.min(h) * w)?;
        let mut depth = Map::new(1, h, w)?;
        for y in (0..h).step_by(ROWS) {
            let rows = y..(y + ROWS).min(h);
            let needed = predict
                .layer(shape)?
                .shape()
                .input_rows(rows.clone())
                .map_err(|_| Error::Shape)?;
            let src = &mut input[..needed.len() * w * 32];
            resize.fill_band(self.io, &head, 0, needed, src);
            let band = &mut hidden[..rows.len() * w * 32];
            predict.run_relu_band(self.io, shape, rows.clone(), src, band)?;
            let dst = &mut depth.data[rows.start * w..rows.end * w];
            project
                .layer(Image {
                    height: rows.len(),
                    ..shape
                })?
                .run_scheduled(band, dst, self.io.planes())
                .map_err(|_| Error::Shape)?;
        }
        Ok(depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Weights<'a>(&'a [u8]);

    impl ModelIo for Weights<'_> {
        fn len(&mut self, _: u32) -> Result<u64> {
            Ok(self.0.len() as u64)
        }
        fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<()> {
            assert_eq!(file, 0);
            assert!(out.len() <= 64 * 1024);
            out.copy_from_slice(&self.0[offset as usize..][..out.len()]);
            Ok(())
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
            Err(Error::Io)
        }
    }

    #[test]
    fn resident_filter_reads_contiguous_weights_across_the_64_kib_boundary() {
        let mut x = Map::new(48, 3, 37).unwrap();
        for (i, v) in x.data.iter_mut().enumerate() {
            *v = (i % 71) as f32 - 33.;
        }
        let weights: Vec<_> = (0..64 * 48 * 9)
            .map(|i| (i % 19) as f32 / 11. - 1.)
            .collect();
        for bias in [false, true] {
            let b = [if bias { 0.25 } else { 0. }; 64];
            let prefix = if bias { &b[..] } else { &[] };
            let encoded: Vec<_> = prefix
                .iter()
                .chain(&weights)
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let mut model = Model {
                io: &mut Weights(&encoded),
                pos: 0,
                end: encoded.len() as u64,
            };
            let y = model.conv(&x, 64, 3, 1, 1, bias).unwrap();
            assert_eq!(model.pos, model.end);
            let mut expected = super::super::zeros(y.data.len()).unwrap();
            let shape = conv::Conv2d::new(x.image, 64, [3; 2], [1; 2], [1; 2], 1).unwrap();
            conv::Layer::fp32(shape, &weights, &b, false)
                .unwrap()
                .run_scheduled(&x.data, &mut expected, model.io.planes())
                .unwrap();
            assert!(
                expected
                    .iter()
                    .zip(y.data.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}
