//! SigLIP ViT encoder and Idefics3 pixel-shuffle connector.
//! CHW maps keep patch positions adjacent for Nomi attention and projection.
use super::{Error, ModelIo, Result, zeros};
use alloc::vec::Vec;
use nomi::{Image, attention, conv};
use nomi_model_io::FeatureValues;

const D: usize = 768;
const HIDDEN: usize = 4 * D;
const HIDDEN_BAND: usize = 256;
const PATCH: usize = 16;
const TEXT: usize = 576;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DownLayout {
    Rows,
    Bands,
}

fn query_tile(n: usize) -> usize {
    let fallback = if cfg!(target_arch = "xtensa") { 16 } else { 56 };
    n.min(attention::ProjectedHead::preferred_tile_64().unwrap_or(fallback))
}

struct Vision<'a, I> {
    layout: DownLayout,
    io: &'a mut I,
    pos: u64,
    end: u64,
    resident: bool,
    bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
struct Linear {
    bias: Option<u64>,
    weight: u64,
    dim: usize,
}

impl<I: ModelIo> Vision<'_, I> {
    fn take(&mut self, count: usize) -> Result<u64> {
        let start = self.pos;
        self.pos = self
            .pos
            .checked_add(2 * count as u64)
            .ok_or(Error::Format)?;
        if self.pos > self.end {
            return Err(Error::Format);
        }
        Ok(start)
    }

    fn read(&mut self, mut pos: u64, dst: &mut [f32]) -> Result<()> {
        for part in dst.chunks_mut(self.bytes.len() / 2) {
            let b = &mut self.bytes[..part.len() * 2];
            self.io.read(0, pos, b)?;
            for (v, &raw) in part.iter_mut().zip(b.as_chunks::<2>().0) {
                *v = f32::from_bits((u16::from_le_bytes(raw) as u32) << 16);
            }
            pos += b.len() as u64;
        }
        Ok(())
    }

    fn vector(&mut self, n: usize) -> Result<Vec<f32>> {
        let pos = self.take(n)?;
        let mut out = zeros(n)?;
        self.read(pos, &mut out)?;
        Ok(out)
    }

    fn linear(
        &mut self,
        x: &[f32],
        n: usize,
        channels: usize,
        bias: bool,
    ) -> Result<FeatureValues> {
        let layer = self.affine(x.len() / n, channels, bias)?;
        self.project(x, n, layer, 0, channels)
    }

    fn affine(&mut self, dim: usize, channels: usize, bias: bool) -> Result<Linear> {
        let bias = if bias {
            Some(self.take(channels)?)
        } else {
            None
        };
        Ok(Linear {
            bias,
            weight: self.take(channels * dim)?,
            dim,
        })
    }

    fn project(
        &mut self,
        x: &[f32],
        n: usize,
        layer: Linear,
        start: usize,
        channels: usize,
    ) -> Result<FeatureValues> {
        let dim = layer.dim;
        let mut bias = zeros(channels)?;
        if let Some(at) = layer.bias {
            self.read(at + 2 * start as u64, &mut bias)?;
        }
        let capacity = (16384 / dim).clamp(1, channels);
        let workers = self.io.planes().parallelism(capacity, dim * n).clamp(1, 2);
        let group = workers * conv::pointwise_row_group(dim, n);
        let chunk = if capacity >= group && capacity < channels {
            capacity / group * group
        } else {
            capacity
        };
        let mut weights = zeros(dim * chunk)?;
        let mut out = FeatureValues::zeros(n * channels)?;
        for first in (0..channels).step_by(chunk) {
            let rows = chunk.min(channels - first);
            let tile = &mut weights[..rows * dim];
            let offset = layer.weight + (2 * (start + first) * dim) as u64;
            self.read(offset, tile)?;
            let shape = conv::Conv2d::new(
                Image {
                    channels: dim,
                    height: 1,
                    width: n,
                },
                rows,
                [1; 2],
                [1; 2],
                [0; 2],
                1,
            )
            .map_err(|_| Error::Shape)?;
            conv::Layer::fp32(shape, tile, &bias[first..first + rows], false)
                .and_then(|layer| {
                    layer.run_scheduled(
                        x,
                        &mut out[first * n..(first + rows) * n],
                        self.io.planes(),
                    )
                })
                .map_err(|_| Error::Shape)?;
        }
        Ok(out)
    }

    fn norm(&mut self, x: &mut [f32], n: usize) -> Result<()> {
        let bias = self.vector(D)?;
        let weight = self.vector(D)?;
        for i in 0..n {
            let row = || x[i..].iter().step_by(n);
            let mean = row().sum::<f32>() / D as f32;
            let variance = row().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / D as f32;
            let inv = 1.0 / libm::sqrtf(variance + 1e-6);
            for (j, v) in x[i..].iter_mut().step_by(n).enumerate() {
                *v = (*v - mean) * inv * weight[j] + bias[j];
            }
        }
        Ok(())
    }

    fn embed(&mut self, rgb: &[u8], side: usize) -> Result<FeatureValues> {
        let grid = side / PATCH;
        let patches = grid * grid;
        let mut data = FeatureValues::zeros(D * patches)?;
        for y in 0..side {
            for x in 0..side {
                for c in 0..3 {
                    let ci = (c * PATCH + y % PATCH) * PATCH + x % PATCH;
                    let pi = (y / PATCH) * grid + x / PATCH;
                    data[ci * patches + pi] = rgb[(y * side + x) * 3 + c] as f32 / 127.5 - 1.0;
                }
            }
        }
        let mut features = self.linear(&data, patches, D, true)?;
        let pos = self.take(32 * 32 * D)?;
        let mut row = zeros(D)?;
        for y in 0..grid {
            for x in 0..grid {
                // Bucket the patch's fractional starting coordinate into the
                // pretrained 32×32 position embedding grid.
                let bucket = (y * 32 / grid) * 32 + x * 32 / grid;
                self.read(pos + (bucket * D * 2) as u64, &mut row)?;
                for (c, &v) in row.iter().enumerate() {
                    features[c * patches + y * grid + x] += v;
                }
            }
        }
        Ok(features)
    }

    // Spill the residual when a full-width feedforward layer would exceed RAM.
    fn save(&mut self, x: &[f32]) -> Result<Option<Vec<f32>>> {
        if !self.resident {
            self.io.write(3, 0, bytemuck::cast_slice(x))?;
            Ok(None)
        } else {
            let mut copy = zeros(x.len())?;
            copy.copy_from_slice(x);
            Ok(Some(copy))
        }
    }

    fn restore(&mut self, x: &mut [f32], saved: Option<Vec<f32>>) -> Result<()> {
        if let Some(saved) = saved {
            for (v, r) in x.iter_mut().zip(saved) {
                *v += r;
            }
        } else {
            let chunk = self.bytes.len() / 4;
            for (i, dst) in x.chunks_mut(chunk).enumerate() {
                let raw = &mut self.bytes[..dst.len() * 4];
                self.io.read(3, (4 * i * chunk) as u64, raw)?;
                for (v, &b) in dst.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *v += f32::from_ne_bytes(b);
                }
            }
        }
        Ok(())
    }

    fn block(&mut self, x: &mut FeatureValues, n: usize) -> Result<()> {
        self.io.phase(c"vision.norm");
        let saved = self.save(x)?;
        self.norm(x, n)?;
        let q = self.affine(D, D, true)?;
        let k = self.affine(D, D, true)?;
        let v = self.affine(D, D, true)?;
        let mut attended = FeatureValues::zeros(n * D)?;
        let mut head = attention::ProjectedHead {
            queries: n,
            keys: n,
            depth: 64,
            channels: 64,
            q_stride: n,
            k_stride: n,
            out_stride: n,
            tile: 1,
        };
        let per_query = head.scratch_elements().map_err(|_| Error::Shape)?;
        for h in 0..D / 64 {
            self.io.phase(c"vision.qkv");
            let q = self.project(x, n, q, h * 64, 64)?;
            let k = self.project(x, n, k, h * 64, 64)?;
            let v = self.project(x, n, v, h * 64, 64)?;
            self.io.phase(c"vision.attention");
            let (dst, unused) = attended[h * 64 * n..].split_at_mut(64 * n);
            // Later head outputs have no live values. For the last head all
            // three projections are finished, so its input map is also free.
            let scratch = if unused.is_empty() {
                &mut x[..]
            } else {
                unused
            };
            head.tile = query_tile(n).min(scratch.len() / per_query);
            head.run([&q, &k, &v], dst, scratch, 0.125, self.io.planes())
                .map_err(|_| Error::Shape)?;
        }
        self.io.phase(c"vision.attn_out");
        drop(core::mem::take(x));
        *x = self.linear(&attended, n, D, true)?;
        drop(attended);
        self.restore(x, saved)?;

        self.io.phase(c"vision.ffn");
        let saved = self.save(x)?;
        self.norm(x, n)?;
        let up = self.affine(D, HIDDEN, true)?;
        let down = self.affine(HIDDEN, D, true)?;
        if self.layout == DownLayout::Bands {
            *x = self.blocked_mlp(x, n, up, down)?;
        } else if self.resident {
            *x = self.row_mlp(x, n, up, down)?;
        } else {
            // The original row-major archive can be read sequentially per
            // token tile even when its full hidden activation does not fit.
            for first in (0..n).step_by(128) {
                let len = 128.min(n - first);
                let mut tile = FeatureValues::zeros(len * D)?;
                for (src, dst) in x.chunks_exact(n).zip(tile.chunks_exact_mut(len)) {
                    dst.copy_from_slice(&src[first..first + len]);
                }
                let delta = self.row_mlp(&tile, len, up, down)?;
                for (dst, src) in x.chunks_exact_mut(n).zip(delta.chunks_exact(len)) {
                    dst[first..first + len].copy_from_slice(src);
                }
            }
        }
        self.restore(x, saved)
    }

    fn row_mlp(&mut self, x: &[f32], n: usize, up: Linear, down: Linear) -> Result<FeatureValues> {
        let mut ff = self.project(x, n, up, 0, HIDDEN)?;
        activate(&mut ff);
        self.project(&ff, n, down, 0, D)
    }

    // Keep all spatial positions in each hidden-channel block. This lets
    // every up/down weight serve the whole image on its only read from SD.
    fn blocked_mlp(
        &mut self,
        x: &[f32],
        n: usize,
        up: Linear,
        down: Linear,
    ) -> Result<FeatureValues> {
        let band = HIDDEN_BAND;
        let mut out = FeatureValues::zeros(D * n)?;
        let mut bias = zeros(D)?;
        self.read(down.bias.ok_or(Error::Format)?, &mut bias)?;
        for (dst, &b) in out.chunks_exact_mut(n).zip(&bias) {
            dst.fill(b);
        }
        let rows = 16384 / band;
        let mut weights = zeros(rows * band)?;
        for first in (0..HIDDEN).step_by(band) {
            let mut ff = self.project(x, n, up, first, band)?;
            activate(&mut ff);
            for (group, dest) in out.chunks_mut(rows * n).enumerate() {
                let count = dest.len() / n;
                let tile = &mut weights[..count * band];
                let offset = first * D + group * rows * band;
                self.read(down.weight + (2 * offset) as u64, tile)?;
                conv::accumulate_pointwise(&ff, tile, dest, n, self.io.planes())
                    .map_err(|_| Error::Shape)?;
            }
        }
        Ok(out)
    }

    fn connector(&mut self, x: &[f32], grid: usize) -> Result<Vec<f32>> {
        let n = grid * grid;
        let side = grid / 4;
        let images = side * side;
        let mut shuffled = FeatureValues::zeros(n * D)?;
        for y in 0..grid {
            for j in 0..grid {
                let token = (y / 4) * side + j / 4;
                let sub = (y % 4) * 4 + j % 4;
                for c in 0..D {
                    shuffled[(sub * D + c) * images + token] = x[c * n + y * grid + j];
                }
            }
        }
        let projected = self.linear(&shuffled, images, TEXT, false)?;
        let mut rows = zeros(images * TEXT)?;
        for (c, plane) in projected.chunks_exact(images).enumerate() {
            for (k, &v) in plane.iter().enumerate() {
                rows[k * TEXT + c] = v;
            }
        }
        Ok(rows)
    }
}

fn activate(ff: &mut [f32]) {
    for v in ff {
        *v *= 0.5 * (1.0 + libm::tanhf(0.797_884_6 * (*v + 0.044_715 * *v * *v * *v)));
    }
}

pub(super) fn run(
    io: &mut impl ModelIo,
    rgb: Vec<u8>,
    side: usize,
    end: u64,
    layout: DownLayout,
) -> Result<Vec<f32>> {
    let grid = side / PATCH;
    let n = grid * grid;
    // Three D-wide maps include the saved residual. During attention the
    // other live buffers are one head of Q/K/V. Queries borrow unused maps.
    // During feedforward only the selected expansion block is live.
    let expansion = match layout {
        DownLayout::Rows => HIDDEN,
        DownLayout::Bands => HIDDEN_BAND,
    };
    let attention = 3 * 64 * n;
    let live = 3 * D * n + attention.max(expansion * n);
    let resident = 4 * live + 512 * 1024 <= io.external_ram_bytes();
    io.phase(c"vision.embed");
    let mut vision = Vision {
        io,
        layout,
        pos: 24,
        end,
        resident,
        bytes: zeros(32 * 1024)?,
    };
    let mut x = vision.embed(&rgb, side)?;
    drop(rgb);
    for _ in 0..12 {
        vision.block(&mut x, n)?;
    }
    vision.io.phase(c"vision.connector");
    vision.norm(&mut x, n)?;
    let out = vision.connector(&x, grid)?;
    if vision.pos != end {
        return Err(Error::Format);
    }
    Ok(out)
}
