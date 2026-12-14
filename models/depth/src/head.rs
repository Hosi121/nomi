//! Keep the two largest DPT resize/convolution stages in row bands.
use super::{Error, Image, Map, Model, ModelIo, Result, Vec, conv, resize::Bilinear, zeros};

// Eight output rows amortize dispatch while bounding both 32/64-channel work buffers.
const ROWS: usize = 8;

pub(super) struct Filter {
    weights: Vec<f32>,
    bias: Vec<f32>,
    kernel: usize,
}

impl Filter {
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
        let mut weights = zeros(input * output * kernel * kernel)?;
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
        rows: core::ops::Range<usize>,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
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
                resize.fill(&fused, needed.clone(), &mut input[..n]);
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
            resize.fill(&head, needed, src);
            let band = &mut hidden[..rows.len() * w * 32];
            predict.run_band(self.io, shape, rows.clone(), src, band)?;
            for v in band.iter_mut() {
                *v = v.max(0.0);
            }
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
