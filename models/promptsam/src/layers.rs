//! Image and prompt tokens use channel-major layout so linear maps can use the
//! same tiled FP32 convolution kernel on the host and both ESP targets.
use super::{Error, ModelIo, Result, Vec, filled, try_map};
use nomi::{
    Image, attention,
    conv::{Conv2d, Fp32, Layer, PlaneExecutor},
};

use nomi_model_io::FeatureValues;

pub struct Features {
    pub channels: usize,
    pub positions: usize,
    pub values: FeatureValues,
}

impl Features {
    pub fn zeros(channels: usize, positions: usize) -> Result<Self> {
        let size = channels.checked_mul(positions).ok_or(Error::Shape)?;
        Ok(Self {
            channels,
            positions,
            values: FeatureValues::zeros(size)?,
        })
    }

    pub fn copy(&self) -> Result<Self> {
        let mut output = Self::zeros(self.channels, self.positions)?;
        output.values.copy_from_slice(&self.values);
        Ok(output)
    }

    pub fn add(&mut self, rhs: &Self) -> Result<()> {
        if self.channels != rhs.channels || self.positions != rhs.positions {
            return Err(Error::Shape);
        }
        for (dst, &value) in self.values.iter_mut().zip(rhs.values.iter()) {
            *dst += value;
        }
        Ok(())
    }

    pub fn plus(&self, rhs: &Self) -> Result<Self> {
        let mut x = self.copy()?;
        x.add(rhs)?;
        Ok(x)
    }

    pub fn gelu(&mut self, executor: &dyn PlaneExecutor) {
        let cost = self.values.len().saturating_mul(16);
        executor.for_ranges(&mut self.values, cost, &mut || {}, &|_, data| {
            for x in data {
                *x = 0.5 * *x * (1. + libm::erff(*x * core::f32::consts::FRAC_1_SQRT_2));
            }
        });
    }

    pub fn token(&self, index: usize) -> Result<Self> {
        let mut token = Self::zeros(self.channels, 1)?;
        for (dst, plane) in token
            .values
            .iter_mut()
            .zip(self.values.chunks_exact(self.positions))
        {
            *dst = *plane.get(index).ok_or(Error::Shape)?;
        }
        Ok(token)
    }
}

type FilterTileJob<'job> = dyn for<'tile> FnMut(
        &Layer<'tile, Fp32<'tile>>,
        core::ops::Range<usize>,
        &dyn PlaneExecutor,
    ) -> Result<()>
    + 'job;

pub struct Model<'a, I> {
    pub io: &'a mut I,
    pub position: u64,
    pub end: u64,
    tile: Vec<f32>,
    pub weights: super::weights::Weights,
    pub trace_parts: bool,
}

impl<'a, I: ModelIo> Model<'a, I> {
    pub fn new(io: &'a mut I, start: u64, end: u64) -> Result<Self> {
        Ok(Self {
            io,
            position: start,
            end,
            tile: filled(16384, 0.)?,
            weights: super::weights::Weights::default(),
            trace_parts: true,
        })
    }

    pub fn phase(&mut self, name: &'static core::ffi::CStr) {
        if self.trace_parts {
            self.io.phase(name);
        }
    }

    pub fn floats(&mut self, count: usize) -> Result<Vec<f32>> {
        let end = self.position + count as u64 * 4;
        if end > self.end {
            return Err(Error::Format);
        }
        let mut data = filled(count, 0f32)?;
        self.weights.read(self.io, self.position, &mut data)?;
        self.position = end;
        Ok(data)
    }

    pub fn linear(&mut self, input: &Features, width: usize) -> Result<Features> {
        self.conv(input, width, None, true)
    }

    pub fn conv(
        &mut self,
        input: &Features,
        width: usize,
        grid: Option<usize>,
        bias: bool,
    ) -> Result<Features> {
        let mut output = Features::zeros(width, input.positions)?;
        self.conv_into(input, grid, bias, &mut output)?;
        Ok(output)
    }

    pub fn conv_into(
        &mut self,
        input: &Features,
        grid: Option<usize>,
        bias: bool,
        output: &mut Features,
    ) -> Result<()> {
        let width = output.channels;
        if output.positions != input.positions {
            return Err(Error::Shape);
        }
        let bias = if bias {
            self.floats(width)?
        } else {
            filled(width, 0.)?
        };
        self.convolve_rows(input, grid, &bias, &mut output.values)
    }

    pub fn convolve_rows(
        &mut self,
        input: &Features,
        grid: Option<usize>,
        bias: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let width = bias.len();
        let (height, cols, k) = match grid {
            Some(n) => (n, n, 3),
            None => (1, input.positions, 1),
        };
        if height * cols != input.positions || width * input.positions != output.len() {
            return Err(Error::Shape);
        }
        let image = Image {
            channels: input.channels,
            height,
            width: cols,
        };
        self.filter_tiles(image, k, bias, &mut |layer, range, executor| {
            layer
                .run_scheduled(&input.values, &mut output[range], executor)
                .map_err(|_| Error::Shape)
        })
    }

    // A decoder batch has independent activations and identical learned filters.
    // Apply each weight tile to every query before advancing the SD cursor.
    pub fn linear_batch(&mut self, inputs: &[Features], width: usize) -> Result<Vec<Features>> {
        let x = inputs.first().ok_or(Error::Shape)?;
        if x.positions == 11 {
            return self.linear_tokens(inputs, width);
        }
        let image = Image {
            channels: x.channels,
            height: 1,
            width: x.positions,
        };
        let bias = self.floats(width)?;
        let mut outputs = try_map(inputs, &mut |input| {
            if input.channels != x.channels || input.positions != x.positions {
                return Err(Error::Shape);
            }
            Features::zeros(width, x.positions)
        })?;
        self.filter_tiles(image, 1, &bias, &mut |layer, range, executor| {
            for (input, output) in inputs.iter().zip(&mut outputs) {
                layer
                    .run_scheduled(&input.values, &mut output.values[range.clone()], executor)
                    .map_err(|_| Error::Shape)?;
            }
            Ok(())
        })?;
        Ok(outputs)
    }

    // Each decoder query has eleven sparse tokens. Pack independent positions
    // into complete pointwise strips, then discard the unused tail lanes before
    // attention or normalization can access them.
    fn linear_tokens(&mut self, inputs: &[Features], width: usize) -> Result<Vec<Features>> {
        let first = &inputs[0];
        let n = first.positions;
        let positions = inputs.len() * n;
        // The four-row P4 kernel consumes six positions at a time. It
        // can project three prompts in 36 lanes and a single one in 12.
        let compact = positions.next_multiple_of(6);
        let stride = if nomi::conv::pointwise_row_group(first.channels, compact) == 4 {
            compact
        } else {
            positions.next_multiple_of(if cfg!(target_arch = "xtensa") { 8 } else { 14 })
        };
        let mut packed = Features::zeros(first.channels, stride)?;
        for (i, input) in inputs.iter().enumerate() {
            if input.channels != first.channels || input.positions != n {
                return Err(Error::Shape);
            }
            for (dst, src) in packed
                .values
                .chunks_exact_mut(stride)
                .zip(input.values.chunks_exact(n))
            {
                dst[i * n..(i + 1) * n].copy_from_slice(src);
            }
        }
        let projected = self.linear(&packed, width)?;
        drop(packed);
        let mut outputs = try_map(inputs, &mut |_| Features::zeros(width, n))?;
        for (i, output) in outputs.iter_mut().enumerate() {
            for (src, dest) in projected
                .values
                .chunks_exact(stride)
                .zip(output.values.chunks_exact_mut(n))
            {
                dest.copy_from_slice(&src[i * n..(i + 1) * n]);
            }
        }
        Ok(outputs)
    }

    #[inline(never)]
    fn filter_tiles(
        &mut self,
        image: Image,
        k: usize,
        bias: &[f32],
        apply: &mut FilterTileJob<'_>,
    ) -> Result<()> {
        let row = image.channels * k * k;
        let tile_rows = self.tile.len() / row;
        let width = bias.len();
        if tile_rows == 0 || self.position + width as u64 * row as u64 * 4 > self.end {
            return Err(Error::Format);
        }
        let plane = image.height * image.width;
        for first in (0..width).step_by(tile_rows) {
            let rows = (width - first).min(tile_rows);
            let weights =
                self.weights
                    .tile(self.io, self.position, &mut self.tile[..rows * row])?;
            self.position += (weights.len() * 4) as u64;
            let shape = Conv2d::new(image, rows, [k; 2], [1; 2], [k / 2; 2], 1)
                .map_err(|_| Error::Shape)?;
            let layer = Layer::fp32(shape, weights, &bias[first..first + rows], false)
                .map_err(|_| Error::Shape)?;
            apply(
                &layer,
                first * plane..(first + rows) * plane,
                self.io.planes(),
            )?;
        }
        Ok(())
    }

    pub fn norm(&mut self, x: &mut Features, epsilon: f32) -> Result<()> {
        self.norm_batch(core::slice::from_mut(x), epsilon)
    }

    pub fn norm_batch(&mut self, inputs: &mut [Features], epsilon: f32) -> Result<()> {
        let channels = inputs.first().ok_or(Error::Shape)?.channels;
        let weights = self.floats(channels)?;
        let bias = self.floats(channels)?;
        for x in inputs {
            let mut mean = filled(x.positions, 0f32)?;
            let mut inv = filled(x.positions, 0f32)?;
            for row in x.values.chunks_exact(x.positions) {
                for (sum, &v) in mean.iter_mut().zip(row) {
                    *sum += v;
                }
            }
            for m in &mut mean {
                *m /= x.channels as f32;
            }
            for row in x.values.chunks_exact(x.positions) {
                for ((var, &m), &v) in inv.iter_mut().zip(&mean).zip(row) {
                    *var += (v - m) * (v - m);
                }
            }
            for v in &mut inv {
                *v = 1. / libm::sqrtf(*v / x.channels as f32 + epsilon);
            }
            for (i, row) in x.values.chunks_exact_mut(x.positions).enumerate() {
                for ((v, &m), &scale) in row.iter_mut().zip(&mean).zip(&inv) {
                    *v = ((*v - m) * scale) * weights[i] + bias[i];
                }
            }
        }
        Ok(())
    }

    pub fn group_norm_batch(&mut self, inputs: &mut [Features]) -> Result<()> {
        let channels = inputs.first().ok_or(Error::Shape)?.channels;
        let scale = self.floats(channels)?;
        let bias = self.floats(channels)?;
        for x in inputs {
            let n = x.values.len() as f32;
            let mean = x
                .values
                .chunks(64)
                .map(|b| b.iter().sum::<f32>())
                .sum::<f32>()
                / n;
            let var = x
                .values
                .chunks(64)
                .map(|b| b.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>())
                .sum::<f32>()
                / n;
            let inv = 1. / libm::sqrtf(var + 1e-5);
            for (c, row) in x.values.chunks_exact_mut(x.positions).enumerate() {
                for v in row {
                    *v = (*v - mean) * inv * scale[c] + bias[c];
                }
            }
        }
        Ok(())
    }

    pub fn mlp_batch(
        &mut self,
        x: &[Features],
        hidden: usize,
        out: usize,
        layers: usize,
    ) -> Result<Vec<Features>> {
        let mut y = self.linear_batch(x, hidden)?;
        for _ in 1..layers {
            for features in &mut y {
                features.gelu(self.io.planes());
            }
            y = self.linear_batch(&y, hidden)?;
        }
        for features in &mut y {
            features.gelu(self.io.planes());
        }
        self.linear_batch(&y, out)
    }
}

pub fn attend(
    executor: &dyn nomi::conv::PlaneExecutor,
    qkv: [&[f32]; 3],
    queries: usize,
    keys: usize,
    width: usize,
    heads: usize,
) -> Result<Features> {
    let depth = width / heads;
    let mut out = Features::zeros(width, queries)?;
    let shape = attention::Shape {
        heads,
        depth,
        channels: depth,
        queries,
        keys,
    };
    let mut scratch = filled(
        shape.scratch_elements(executor).map_err(|_| Error::Shape)?,
        0.,
    )?;
    shape
        .run_scheduled(
            qkv,
            &mut out.values,
            &mut scratch,
            1. / libm::sqrtf(depth as f32),
            executor,
            &mut || {},
        )
        .map_err(|_| Error::Shape)?;
    Ok(out)
}

/// PyTorch bicubic interpolation with half-pixel centers, border replication,
/// and Keys' cubic convolution coefficient -0.75.
pub fn cubic_axis(index: usize, from: usize, to: usize) -> [(usize, f32); 4] {
    let f = (index as f32 + 0.5) * (from as f32 / to as f32) - 0.5;
    let base = libm::floorf(f) as isize;
    let t = f - base as f32;
    let a = -0.75;
    let inner = |x: f32| ((a + 2.) * x - (a + 3.)) * x * x + 1.;
    let outer = |x: f32| ((a * x - 5. * a) * x + 8. * a) * x - 4. * a;
    let weights = [outer(t + 1.), inner(t), inner(1. - t), outer(2. - t)];
    core::array::from_fn(|i| {
        (
            (base + i as isize - 1).clamp(0, from as isize - 1) as usize,
            weights[i],
        )
    })
}

pub fn cubic(
    x: &[(usize, f32); 4],
    y: &[(usize, f32); 4],
    at: impl Fn(usize, usize) -> f32,
) -> f32 {
    let mut sum = 0.;
    for &(iy, wy) in y {
        let mut row = 0.;
        for &(ix, wx) in x {
            row += wx * at(iy, ix);
        }
        sum += wy * row;
    }
    sum
}
