//! Image and prompt tokens use channel-major layout so linear maps can use the
//! same tiled FP32 convolution kernel on the host and both ESP targets.
use super::{Error, ModelIo, Result, Vec, filled};
use nomi::{
    Image, attention,
    conv::{Conv2d, Layer},
};

// The S3 pointwise kernel loads aligned groups of four FP registers. Advance
// within the owning allocation so its alignment does not depend on heap layout.
pub struct FeatureValues {
    buffer: Vec<f32>,
    first: usize,
}

impl FeatureValues {
    fn zeros(len: usize) -> Result<Self> {
        let extra = if cfg!(target_arch = "xtensa") { 3 } else { 0 };
        let mut buffer = filled(len.checked_add(extra).ok_or(Error::Shape)?, 0.)?;
        let first = if extra == 0 {
            0
        } else {
            buffer.as_ptr().align_offset(16)
        };
        buffer.truncate(first + len);
        Ok(Self { buffer, first })
    }
}

impl core::ops::Deref for FeatureValues {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.buffer[self.first..]
    }
}

impl core::ops::DerefMut for FeatureValues {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.buffer[self.first..]
    }
}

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

    pub fn gelu(&mut self) {
        for x in self.values.iter_mut() {
            *x = 0.5 * *x * (1. + libm::erff(*x * core::f32::consts::FRAC_1_SQRT_2));
        }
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

pub struct Model<'a, I> {
    pub io: &'a mut I,
    pub position: u64,
    pub end: u64,
    tile: Vec<f32>,
}

impl<'a, I: ModelIo> Model<'a, I> {
    pub fn new(io: &'a mut I, start: u64, end: u64) -> Result<Self> {
        Ok(Self {
            io,
            position: start,
            end,
            tile: filled(16384, 0.)?,
        })
    }

    pub fn floats(&mut self, count: usize) -> Result<Vec<f32>> {
        let end = self.position + count as u64 * 4;
        if end > self.end {
            return Err(Error::Format);
        }
        let mut data = filled(count, 0f32)?;
        self.io
            .read(0, self.position, bytemuck::cast_slice_mut(&mut data))?;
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
        let row = input.channels * k * k;
        let tile_rows = self.tile.len() / row;
        if tile_rows == 0 || self.position + width as u64 * row as u64 * 4 > self.end {
            return Err(Error::Format);
        }
        for first in (0..width).step_by(tile_rows) {
            let rows = (width - first).min(tile_rows);
            let weights = &mut self.tile[..rows * row];
            self.io
                .read(0, self.position, bytemuck::cast_slice_mut(weights))?;
            self.position += (weights.len() * 4) as u64;
            let shape = Conv2d::new(
                Image {
                    channels: input.channels,
                    height,
                    width: cols,
                },
                rows,
                [k; 2],
                [1; 2],
                [k / 2; 2],
                1,
            )
            .map_err(|_| Error::Shape)?;
            Layer::fp32(shape, weights, &bias[first..first + rows], false)
                .and_then(|layer| {
                    layer.run_scheduled(
                        &input.values,
                        &mut output[first * input.positions..(first + rows) * input.positions],
                        self.io.planes(),
                    )
                })
                .map_err(|_| Error::Shape)?;
        }
        Ok(())
    }

    pub fn norm(&mut self, x: &mut Features, epsilon: f32) -> Result<()> {
        let weights = self.floats(x.channels)?;
        let bias = self.floats(x.channels)?;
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
        Ok(())
    }

    pub fn group_norm(&mut self, x: &mut Features) -> Result<()> {
        let scale = self.floats(x.channels)?;
        let bias = self.floats(x.channels)?;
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
        Ok(())
    }

    pub fn mlp(
        &mut self,
        x: &Features,
        hidden: usize,
        out: usize,
        layers: usize,
    ) -> Result<Features> {
        let mut y = self.linear(x, hidden)?;
        y.gelu();
        for _ in 1..layers {
            y = self.linear(&y, hidden)?;
            y.gelu();
        }
        self.linear(&y, out)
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
