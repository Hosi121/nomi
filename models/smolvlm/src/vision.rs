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

// At 3,072 inputs 64 KiB holds just five outputs. Two P4 workers
// require eight to enter the four-row kernel. Try one full wave when
// possible and retain the smaller allocation for fragmented heaps.
fn weight_tile(
    dim: usize,
    channels: usize,
    group: usize,
    largest: usize,
) -> Result<(Vec<f32>, usize)> {
    let capacity = (16384 / dim).clamp(1, channels);
    if capacity < group
        && group <= channels
        && group * dim * 4 <= largest
        && let Ok(bank) = zeros(group * dim)
    {
        return Ok((bank, group));
    }
    let chunk = if capacity >= group && capacity < channels {
        capacity / group * group
    } else {
        capacity
    };
    Ok((zeros(dim * chunk)?, chunk))
}

#[test]
fn weight_tiles_fit_a_complete_wave_or_the_original_buffer() {
    for (dim, channels, group, limit, n) in [
        (3072, D, 8, 98304, 8),
        (3072, D, 8, 98303, 5),
        (3072, D, 2, 65536, 4),
        (768, 64, 8, 65536, 16),
        (12288, TEXT, 2, 98304, 2),
        (12288, TEXT, 8, 65536, 1),
        (3072, 3, 8, 98304, 3),
    ] {
        let (v, rows) = weight_tile(dim, channels, group, limit).unwrap();
        assert_eq!(rows, n);
        assert_eq!(v.len(), dim * n);
    }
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
        let mut out = FeatureValues::zeros(n * channels)?;
        self.project_into(x, n, layer, start, &mut out)?;
        Ok(out)
    }

    fn project_into(
        &mut self,
        x: &[f32],
        n: usize,
        layer: Linear,
        start: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let channels = out.len() / n;
        let dim = layer.dim;
        let mut bias = zeros(channels)?;
        if let Some(at) = layer.bias {
            self.read(at + 2 * start as u64, &mut bias)?;
        }
        let workers = self.io.planes().parallelism(channels, dim * n).clamp(1, 2);
        let group = workers * conv::pointwise_row_group(dim, n);
        let (mut weights, chunk) =
            weight_tile(dim, channels, group, self.io.largest_external_block())?;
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
        Ok(())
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

    fn embed(&mut self, rgb: &[u8], side: usize, data: &mut [f32]) -> Result<FeatureValues> {
        let grid = side / PATCH;
        let patches = grid * grid;
        for y in 0..side {
            for x in 0..side {
                for c in 0..3 {
                    let ci = (c * PATCH + y % PATCH) * PATCH + x % PATCH;
                    let pi = (y / PATCH) * grid + x / PATCH;
                    data[ci * patches + pi] = rgb[(y * side + x) * 3 + c] as f32 / 127.5 - 1.0;
                }
            }
        }
        let mut features = self.linear(data, patches, D, true)?;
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

    fn block(
        &mut self,
        x: &mut FeatureValues,
        attended: &mut FeatureValues,
        n: usize,
    ) -> Result<()> {
        self.io.phase(c"vision.norm");
        let saved = self.save(x)?;
        self.norm(x, n)?;
        let q = self.affine(D, D, true)?;
        let k = self.affine(D, D, true)?;
        let v = self.affine(D, D, true)?;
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
            let (dst, unused) = attended[h * 64 * n..].split_at_mut(64 * n);
            self.project_into(x, n, q, h * 64, dst)?;
            let k = self.project(x, n, k, h * 64, 64)?;
            let v = self.project(x, n, v, h * 64, 64)?;
            self.io.phase(c"vision.attention");
            // Later head outputs have no live values. For the last head all
            // three projections are finished, so its input map is also free.
            let scratch = if unused.is_empty() {
                &mut x[..]
            } else {
                unused
            };
            head.tile = query_tile(n).min(scratch.len() / per_query);
            head.run_in_place([&k, &v], dst, scratch, 0.125, self.io.planes())
                .map_err(|_| Error::Shape)?;
        }
        self.io.phase(c"vision.attn_out");
        let output = self.affine(D, D, true)?;
        self.project_into(attended, n, output, 0, x)?;
        self.restore(x, saved)?;

        self.io.phase(c"vision.ffn");
        let saved = self.save(x)?;
        self.norm(x, n)?;
        let up = self.affine(D, HIDDEN, true)?;
        let down = self.affine(HIDDEN, D, true)?;
        if self.layout == DownLayout::Bands {
            self.blocked_mlp(x, n, up, down, attended)?;
            core::mem::swap(x, attended);
        } else if self.resident {
            let mut ff = self.project(x, n, up, 0, HIDDEN)?;
            activate(self.io.planes(), &mut ff);
            self.project_into(&ff, n, down, 0, x)?;
        } else {
            // The attention output now fits a quarter of the expanded map.
            // Reuse one packed tile for the input and output of the MLP.
            // If the heap is fragmented both tiles fit inside that same map.
            let mut packed;
            let (tile, hidden) = match FeatureValues::zeros(n / 4 * D) {
                Ok(buf) => {
                    packed = buf;
                    (&mut packed[..], &mut attended[..])
                }
                Err(Error::Memory) => attended.split_at_mut(n / 5 * D),
                Err(err) => return Err(err),
            };
            let width = tile.len() / D;
            for first in (0..n).step_by(width) {
                let len = width.min(n - first);
                let tile = &mut tile[..len * D];
                let ff = &mut hidden[..len * HIDDEN];
                for (src, dst) in x.chunks_exact(n).zip(tile.chunks_exact_mut(len)) {
                    dst.copy_from_slice(&src[first..first + len]);
                }
                self.project_into(tile, len, up, 0, ff)?;
                activate(self.io.planes(), ff);
                self.project_into(ff, len, down, 0, tile)?;
                for (dst, src) in x.chunks_exact_mut(n).zip(tile.chunks_exact(len)) {
                    dst[first..first + len].copy_from_slice(src);
                }
            }
        }
        self.restore(x, saved)
    }

    // Keep all spatial positions in each hidden-channel block. This lets
    // every up/down weight serve the whole image on its only read from SD.
    fn blocked_mlp(
        &mut self,
        x: &[f32],
        n: usize,
        up: Linear,
        down: Linear,
        out: &mut [f32],
    ) -> Result<()> {
        let band = HIDDEN_BAND;
        let mut bias = zeros(D)?;
        self.read(down.bias.ok_or(Error::Format)?, &mut bias)?;
        for (dst, &b) in out.chunks_exact_mut(n).zip(&bias) {
            dst.fill(b);
        }
        let rows = 16384 / band;
        let mut weights = zeros(rows * band)?;
        for first in (0..HIDDEN).step_by(band) {
            let mut ff = self.project(x, n, up, first, band)?;
            activate(self.io.planes(), &mut ff);
            for (group, dest) in out.chunks_mut(rows * n).enumerate() {
                let count = dest.len() / n;
                let tile = &mut weights[..count * band];
                let offset = first * D + group * rows * band;
                self.read(down.weight + (2 * offset) as u64, tile)?;
                conv::accumulate_pointwise(&ff, tile, dest, n, self.io.planes())
                    .map_err(|_| Error::Shape)?;
            }
        }
        Ok(())
    }

    fn connector(&mut self, x: &[f32], grid: usize, shuffled: &mut [f32]) -> Result<Vec<f32>> {
        let n = grid * grid;
        let side = grid / 4;
        let images = side * side;
        for y in 0..grid {
            for j in 0..grid {
                let token = (y / 4) * side + j / 4;
                let sub = (y % 4) * 4 + j % 4;
                for c in 0..D {
                    shuffled[(sub * D + c) * images + token] = x[c * n + y * grid + j];
                }
            }
        }
        let projected = self.linear(shuffled, images, TEXT, false)?;
        let mut rows = zeros(images * TEXT)?;
        for (c, plane) in projected.chunks_exact(images).enumerate() {
            for (k, &v) in plane.iter().enumerate() {
                rows[k * TEXT + c] = v;
            }
        }
        Ok(rows)
    }
}

fn activate(ex: &dyn conv::PlaneExecutor, ff: &mut [f32]) {
    // One split spans all channels and positions in this tile, including
    // the narrow bands used by the 8 MiB plan. Keep SigLIP's tanh GELU.
    let cost = ff.len().saturating_mul(16);
    ex.for_ranges(ff, cost, &mut || {}, &|_, chunk| {
        for v in chunk {
            *v *= 0.5 * (1.0 + libm::tanhf(0.797_884_6 * (*v + 0.044_715 * *v * *v * *v)));
        }
    });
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
    // other live buffers are one head of K/V. Q is written in place. Queries borrow unused maps.
    // During feedforward only the selected expansion block is live.
    let expansion = match layout {
        DownLayout::Rows => HIDDEN,
        DownLayout::Bands => HIDDEN_BAND,
    };
    let attention = 2 * 64 * n;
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
    // Retain both aligned maps through the connector. On an 8 MiB S3,
    // returning a 3 MiB map to the heap need not leave an allocation large
    // enough for another aligned map of the very same size.
    let mut spare = FeatureValues::zeros(n * D)?;
    let mut x = vision.embed(&rgb, side, &mut spare)?;
    drop(rgb);
    for _ in 0..12 {
        vision.block(&mut x, &mut spare, n)?;
    }
    vision.io.phase(c"vision.connector");
    vision.norm(&mut x, n)?;
    let out = vision.connector(&x, grid, &mut spare)?;
    if vision.pos != end {
        return Err(Error::Format);
    }
    Ok(out)
}
