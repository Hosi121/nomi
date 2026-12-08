//! Batch-one Depth Anything V2 Small inference. Every model parameter is FP32.
//! Feature maps are CHW. Transformer tokens form the spatial axis of a 1×N map.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;
use nomi::{Image, attention, conv};
use nomi_model_io::{Error, ModelIo};

mod resize;
use resize::{Axis, bilinear, cubic_axis, resize_depth};

const EMBED: usize = 384;
const PATCH: usize = 14;
// The largest supported grid has 70 patches. The two live full-resolution
// 32-channel depth-head maps then occupy 3,512,320 bytes in total.
const MAX_AXIS_PATCHES: usize = 10;
const MAX_PATCHES: usize = 70;

type Result<T> = core::result::Result<T, Error>;

fn zeros<T: Default + Clone>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::Memory)?;
    data.resize(len, T::default());
    Ok(data)
}

struct Map {
    image: Image,
    data: Vec<f32>,
}

impl Map {
    fn new(channels: usize, height: usize, width: usize) -> Result<Self> {
        let image = Image {
            channels,
            height,
            width,
        };
        let len = image.elements().map_err(|_| Error::Shape)?;
        Ok(Self {
            image,
            data: zeros(len)?,
        })
    }

    fn relu(&mut self) {
        for v in &mut self.data {
            *v = v.max(0.0);
        }
    }

    fn add(&mut self, rhs: &Map) -> Result<()> {
        if self.image != rhs.image {
            return Err(Error::Shape);
        }
        for (v, &r) in self.data.iter_mut().zip(&rhs.data) {
            *v += r;
        }
        Ok(())
    }
}

struct Model<'a, I> {
    io: &'a mut I,
    pos: u64,
    end: u64,
}

impl<I: ModelIo> Model<'_, I> {
    fn take(&mut self, floats: usize) -> Result<u64> {
        let next = self
            .pos
            .checked_add(4 * floats as u64)
            .ok_or(Error::Format)?;
        if next > self.end {
            return Err(Error::Format);
        }
        let start = self.pos;
        self.pos = next;
        Ok(start)
    }

    fn read(&mut self, at: u64, out: &mut [f32]) -> Result<()> {
        self.io.read(0, at, bytemuck::cast_slice_mut(out))?;
        #[cfg(target_endian = "big")]
        for x in out {
            *x = f32::from_bits(u32::from_le(x.to_bits()));
        }
        Ok(())
    }

    fn vector(&mut self, n: usize) -> Result<Vec<f32>> {
        let at = self.take(n)?;
        let mut result = zeros(n)?;
        self.read(at, &mut result)?;
        Ok(result)
    }

    fn conv(
        &mut self,
        x: &Map,
        out: usize,
        k: usize,
        stride: usize,
        pad: usize,
        bias: bool,
    ) -> Result<Map> {
        let shape = |n| {
            conv::Conv2d::new(x.image, n, [k; 2], [stride; 2], [pad; 2], 1)
                .map_err(|_| Error::Shape)
        };
        let target = shape(out)?.output();
        let mut y = Map::new(out, target.height, target.width)?;
        let bias = if bias { self.vector(out)? } else { zeros(out)? };
        let row = x.image.channels * k * k;
        // Keep only complete output channels, reading at most ~64 KiB per tile.
        let count = (16 * 1024 / row).max(1).min(out);
        let mut weights = zeros(count * row)?;
        let plane = target.height * target.width;
        for first in (0..out).step_by(count) {
            let end = (first + count).min(out);
            let w = &mut weights[..(end - first) * row];
            let at = self.take(w.len())?;
            self.read(at, w)?;
            let layer = conv::Layer::fp32(shape(end - first)?, w, &bias[first..end], false)
                .map_err(|_| Error::Shape)?;
            layer
                .run_scheduled(
                    &x.data,
                    &mut y.data[first * plane..end * plane],
                    self.io.planes(),
                )
                .map_err(|_| Error::Shape)?;
        }
        Ok(y)
    }

    fn point(&mut self, x: &Map, channels: usize) -> Result<Map> {
        self.conv(x, channels, 1, 1, 0, true)
    }

    fn norm_params(&mut self) -> Result<Norm> {
        Ok(Norm {
            bias: self.vector(EMBED)?,
            weight: self.vector(EMBED)?,
        })
    }

    fn embeddings(&mut self, image: &Map) -> Result<Map> {
        let patches = self.conv(image, EMBED, PATCH, PATCH, 0, true)?;
        let (h, w) = (patches.image.height, patches.image.width);
        let n = h * w + 1;
        let cls = self.vector(EMBED)?;
        let cls_pos = self.vector(EMBED)?;
        let pos_grid = 37;
        let at = self.take(pos_grid * pos_grid * EMBED)?;
        let mut tokens = Map::new(EMBED, 1, n)?;
        for c in 0..EMBED {
            tokens.data[c * n] = cls[c] + cls_pos[c];
        }
        // Bicubic DINOv2 position embeddings, sampled from the original
        // 37×37 grid at this input's patch size. Fetch only the required rows.
        let mut row: Vec<f32> = zeros(pos_grid * EMBED)?;
        let mut positions = zeros(w * EMBED)?;
        for y in 0..h {
            positions.fill(0.0);
            let (ys, wy) = cubic_axis(pos_grid, h, y);
            for (iy, yw) in ys.into_iter().zip(wy) {
                self.read(at + (iy * pos_grid * EMBED * 4) as u64, &mut row)?;
                for x in 0..w {
                    let (xs, wx) = cubic_axis(pos_grid, w, x);
                    for c in 0..EMBED {
                        let value = wx[0] * row[xs[0] * EMBED + c]
                            + wx[1] * row[xs[1] * EMBED + c]
                            + wx[2] * row[xs[2] * EMBED + c]
                            + wx[3] * row[xs[3] * EMBED + c];
                        positions[x * EMBED + c] += yw * value;
                    }
                }
            }
            for x in 0..w {
                let patch = y * w + x;
                for c in 0..EMBED {
                    tokens.data[c * n + 1 + patch] =
                        patches.data[c * (n - 1) + patch] + positions[x * EMBED + c];
                }
            }
        }
        Ok(tokens)
    }

    fn scaled_residual(&mut self, x: &mut Map, increment: Map) -> Result<()> {
        let scale = self.vector(EMBED)?;
        let n = x.image.width;
        for ((dst, src), scale) in x
            .data
            .chunks_exact_mut(n)
            .zip(increment.data.chunks_exact(n))
            .zip(scale)
        {
            for (v, &delta) in dst.iter_mut().zip(src) {
                *v += delta * scale;
            }
        }
        Ok(())
    }

    fn transformer(&mut self, x: &mut Map) -> Result<()> {
        let n = x.image.width;
        let norm = self.norm_params()?.apply(x)?;
        let q = self.point(&norm, EMBED)?;
        let k = self.point(&norm, EMBED)?;
        let v = self.point(&norm, EMBED)?;
        let mut attended = Map::new(EMBED, 1, n)?;
        attention::Shape {
            heads: 6,
            depth: 64,
            channels: 64,
            queries: n,
            keys: n,
        }
        .run(
            [&q.data, &k.data, &v.data],
            &mut attended.data,
            &mut zeros(n * attention::QUERY_TILE)?,
            0.125,
            || {},
        )
        .map_err(|_| Error::Shape)?;
        let projected = self.point(&attended, EMBED)?;
        self.scaled_residual(x, projected)?;
        let norm = self.norm_params()?.apply(x)?;
        let mut mlp = self.point(&norm, EMBED * 4)?;
        for v in &mut mlp.data {
            *v *= 0.5 * (1.0 + libm::erff(*v * core::f32::consts::FRAC_1_SQRT_2));
        }
        let projected = self.point(&mlp, EMBED)?;
        self.scaled_residual(x, projected)
    }

    fn reassemble(&mut self, x: &Map, stage: usize) -> Result<Map> {
        let c = [48, 96, 192, 384][stage];
        let projected = self.point(x, c)?;
        let resized = match stage {
            0 | 1 => {
                let f = if stage == 0 { 4 } else { 2 };
                let subpixels = self.point(&projected, c * f * f)?;
                let (h, w) = (x.image.height, x.image.width);
                let mut out = Map::new(c, h * f, w * f)?;
                for ch in 0..c {
                    for y in 0..h * f {
                        for x in 0..w * f {
                            let sc = (ch * f + y % f) * f + x % f;
                            out.data[(ch * h * f + y) * w * f + x] =
                                subpixels.data[(sc * h + y / f) * w + x / f];
                        }
                    }
                }
                out
            }
            2 => projected,
            _ => self.conv(&projected, c, 3, 2, 1, true)?,
        };
        self.conv(&resized, 64, 3, 1, 1, false)
    }

    fn residual_conv(&mut self, x: Map) -> Result<Map> {
        let mut preactivated = Map::new(64, x.image.height, x.image.width)?;
        for (dst, &src) in preactivated.data.iter_mut().zip(&x.data) {
            *dst = src.max(0.0);
        }
        let mut t = self.conv(&preactivated, 64, 3, 1, 1, true)?;
        t.relu();
        let mut y = self.conv(&t, 64, 3, 1, 1, true)?;
        y.add(&x)?;
        Ok(y)
    }

    fn depth(&mut self, input: &Map) -> Result<Map> {
        let h = input.image.height / PATCH;
        let w = input.image.width / PATCH;
        let mut x = self.embeddings(input)?;
        let norm = self.norm_params()?;
        let mut taps = Vec::new();
        taps.try_reserve_exact(4).map_err(|_| Error::Memory)?;
        for layer in 1..=12 {
            self.transformer(&mut x)?;
            if layer % 3 == 0 {
                let normalized = norm.apply(&x)?;
                let mut patch = Map::new(EMBED, h, w)?;
                for (p, tokens) in patch
                    .data
                    .chunks_exact_mut(h * w)
                    .zip(normalized.data.chunks_exact(h * w + 1))
                {
                    p.copy_from_slice(&tokens[1..]);
                }
                taps.push(patch);
            }
        }
        drop(x);
        for (i, tap) in taps.iter_mut().enumerate() {
            *tap = self.reassemble(tap, i)?;
        }
        let mut fused = taps.pop().ok_or(Error::Shape)?;
        for stage in 0..4 {
            if stage > 0 {
                let skip = self.residual_conv(taps.pop().ok_or(Error::Shape)?)?;
                fused.add(&skip)?;
            }
            fused = self.residual_conv(fused)?;
            let (height, width) = taps
                .last()
                .map(|t| (t.image.height, t.image.width))
                .unwrap_or((2 * fused.image.height, 2 * fused.image.width));
            fused = self.point(&bilinear(&fused, height, width)?, 64)?;
        }
        let mut head = self.conv(&fused, 32, 3, 1, 1, true)?;
        drop(fused);
        head = bilinear(&head, h * PATCH, w * PATCH)?;
        head = self.conv(&head, 32, 3, 1, 1, true)?;
        head.relu();
        head = self.point(&head, 1)?;
        head.relu();
        Ok(head)
    }
}

struct Norm {
    bias: Vec<f32>,
    weight: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &Map) -> Result<Map> {
        let n = x.image.width;
        let mut y = Map::new(EMBED, 1, n)?;
        for token in 0..n {
            let values = || x.data[token..].iter().step_by(n).copied();
            let mean = values().sum::<f32>() / EMBED as f32;
            let variance = values().map(|v| (v - mean) * (v - mean)).sum::<f32>() / EMBED as f32;
            let inv = 1.0 / libm::sqrtf(variance + 1e-6);
            for (c, v) in values().enumerate() {
                y.data[c * n + token] = (v - mean) * inv * self.weight[c] + self.bias[c];
            }
        }
        Ok(y)
    }
}

fn input(io: &mut impl ModelIo) -> Result<(Map, usize, usize)> {
    let mut header = [0; 24];
    io.read(1, 0, &mut header)?;
    if &header[..8] != b"NDRGB001" {
        return Err(Error::Format);
    }
    let mut dims = [0; 4];
    for (dim, bytes) in dims.iter_mut().zip(header[8..].as_chunks::<4>().0) {
        *dim = u32::from_le_bytes(*bytes) as usize;
    }
    let [sw, sh, nw, nh] = dims;
    if [nw, nh]
        .iter()
        .any(|x| !(PATCH..=MAX_AXIS_PATCHES * PATCH).contains(x) || x % PATCH != 0)
        || (nw / PATCH) * (nh / PATCH) > MAX_PATCHES
        || [sw, sh].iter().any(|x| !(1..=512).contains(x))
    {
        return Err(Error::Shape);
    }
    let bytes = sw * sh * 3;
    if io.len(1)? != 24 + bytes as u64 {
        return Err(Error::Format);
    }
    let mut rgb = zeros(bytes)?;
    io.read(1, 24, &mut rgb)?;
    let mut x = Map::new(3, nh, nw)?;
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    for y in 0..nh {
        let ay = Axis::new(sh, nh, y, false);
        for j in 0..nw {
            let ax = Axis::new(sw, nw, j, false);
            for c in 0..3 {
                let p = |i, j| rgb[(i * sw + j) * 3 + c] as f32 / 255.0;
                let v = ay.mix(
                    ax.mix(p(ay.lo, ax.lo), p(ay.lo, ax.hi)),
                    ax.mix(p(ay.hi, ax.lo), p(ay.hi, ax.hi)),
                );
                x.data[(c * nh + y) * nw + j] = (v - mean[c]) / std[c];
            }
        }
    }
    Ok((x, sh, sw))
}

/// Read file 0 (FP32 model) and file 1 (RGB8 image). Write file 2 as a
/// little-endian FP32 relative depth map at the source image's own resolution.
pub fn run(io: &mut impl ModelIo) -> Result<()> {
    let (x, h, w) = input(io)?;
    let mut magic = [0; 8];
    io.read(0, 0, &mut magic)?;
    if &magic != b"NDPTH001" {
        return Err(Error::Format);
    }
    let end = io.len(0)?;
    let mut model = Model { io, pos: 8, end };
    let depth = model.depth(&x)?;
    if model.pos != end {
        return Err(Error::Format);
    }
    resize_depth(io, &depth, h, w)
}
