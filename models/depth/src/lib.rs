//! Batch-one Depth Anything V2 Small inference. Every model parameter is FP32.
//! Feature maps are CHW. Transformer tokens form the spatial axis of a 1×N map.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;
use nomi::{Image, conv};
use nomi_model_io::{Error, FeatureValues, ModelIo};

mod attention;
mod encoder;
mod head;
mod pyramid;
mod resize;
mod spatial;
mod spool;
mod stream;
use resize::{Axis, bilinear, cubic_axis, resize_depth};

const EMBED: usize = 384;
const PATCH: usize = 14;
// A patch is a non-overlapping [channel, y, x] dot product. Store its
// elements as channels during resize to project all patches in one pass.
// A fused pointwise multiply-add would change the original spatial sums.
const PACK_SIDE: usize = if conv::POINTWISE_FMA { 1 } else { PATCH };
const PATCH_KERNEL: usize = PATCH / PACK_SIDE;
// Bound resident encoder features and DPT skip maps independently of aspect ratio.
const MAX_AXIS_PATCHES: usize = 37;

type Result<T> = core::result::Result<T, Error>;

fn zeros<T: Default + Clone>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::Memory)?;
    data.resize(len, T::default());
    Ok(data)
}

/// Select the four-float-load S3 layout or the P4 layout. Native
/// comparisons model the two deployment profiles using their PSRAM budgets.
fn s3_layout(io: &impl ModelIo) -> bool {
    cfg!(target_arch = "xtensa")
        || (!cfg!(target_arch = "riscv32") && io.external_ram_bytes() < 16 << 20)
}

fn weight_tile(limit: usize, out: usize, group: usize) -> usize {
    // Keep the last partial group at the end of the layer. Splitting it
    // across reads would send those rows to the scalar path on every tile.
    if limit >= group && limit < out {
        limit / group * group
    } else {
        limit
    }
}

#[test]
fn weight_tiles_fit_the_read_buffer() {
    assert_eq!(weight_tile(16_384 / EMBED, 1536, 8), 40);
    assert_eq!(weight_tile(16_384 / 1536, EMBED, 8), 8);
    assert_eq!(weight_tile(10, EMBED, 1), 10);
    assert_eq!(weight_tile(6, EMBED, 8), 6);
    assert_eq!(weight_tile(10, 10, 8), 10);
}

fn gelu(io: &impl ModelIo, data: &mut [f32]) {
    // Each erff costs several arithmetic operations. Split the flat
    // activation buffer once, including when the MLP runs on a token tile.
    let cost = data.len().saturating_mul(16);
    io.planes().for_ranges(data, cost, &mut || {}, &|_, chunk| {
        for v in chunk {
            *v *= 0.5 * (1.0 + libm::erff(*v * core::f32::consts::FRAC_1_SQRT_2));
        }
    });
}

struct Map {
    image: Image,
    data: FeatureValues,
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
            data: FeatureValues::zeros(len)?,
        })
    }

    /// Copy spatial planes into aligned token rows. The embedding pass
    /// leaves a leading slot for the class token. Other projections only
    /// need trailing padding.
    fn token_rows(&self, pitch: usize, first: usize) -> Result<Self> {
        let n = self.image.height * self.image.width;
        let mut out = Map::new(self.image.channels, 1, pitch)?;
        for (dst, src) in out
            .data
            .chunks_exact_mut(pitch)
            .zip(self.data.chunks_exact(n))
        {
            dst[first..first + n].copy_from_slice(src);
        }
        Ok(out)
    }

    fn relu(&mut self) {
        for v in self.data.iter_mut() {
            *v = v.max(0.0);
        }
    }

    fn add(&mut self, rhs: &Map) -> Result<()> {
        if self.image != rhs.image {
            return Err(Error::Shape);
        }
        for (v, &r) in self.data.iter_mut().zip(rhs.data.iter()) {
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
        // Reuse each patch across all outputs in the resident DPT head.
        // Allocate the complete filter (at most 144 KiB) before consuming
        // any weights. If it does not fit, retain the streamed reader.
        if (k, stride, pad) == (3, 1, 1)
            && out <= 64
            && spatial::eligible(x.image)
            && let Ok(weights) = zeros(out * row)
        {
            head::Filter::load(self, bias, weights, k)?.run_band(
                self.io,
                x.image,
                0..target.height,
                &x.data,
                &mut y.data,
            )?;
            return Ok(y);
        }
        let plane = target.height * target.width;
        // Keep complete output channels in ~64 KiB. Give both workers a
        // full row group whenever possible (four filters on P4, one on S3).
        let limit = (16 * 1024 / row).clamp(1, out);
        let rows = conv::pointwise_row_group(row, plane);
        let count = if k == 1 {
            let workers = self
                .io
                .planes()
                .parallelism(limit, x.data.len())
                .clamp(1, 2);
            weight_tile(limit, out, rows * workers)
        } else {
            limit
        };
        let mut weights = zeros(count * row)?;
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

    /// Compact patch grids have an odd plane stride at 37x37. Pad only
    /// while projecting so S3 can load four adjacent FP32 values at once.
    /// Release the original input before allocating the projected map.
    fn project_grid(&mut self, x: Map, channels: usize) -> Result<Map> {
        let Image { height, width, .. } = x.image;
        let n = height * width;
        let pitch = attention::stride(self.io, n);
        if !s3_layout(self.io) || pitch == n {
            return self.point(&x, channels);
        }
        let Ok(aligned) = x.token_rows(pitch, 0) else {
            return self.point(&x, channels);
        };
        drop(x);
        let mut out = self.point(&aligned, channels)?;
        for c in 1..channels {
            out.data.copy_within(c * pitch..c * pitch + n, c * n);
        }
        out.data.truncate(n * channels);
        out.image.height = height;
        out.image.width = width;
        Ok(out)
    }

    fn norm_params(&mut self) -> Result<Norm> {
        Ok(Norm {
            bias: self.vector(EMBED)?,
            weight: self.vector(EMBED)?,
        })
    }

    fn embeddings(&mut self, image: Map) -> Result<Map> {
        let h = image.image.height / PATCH_KERNEL;
        let w = image.image.width / PATCH_KERNEL;
        let n = attention::stride(self.io, h * w + 1);
        // Put the patch projection directly in the final token buffer.
        // The short-lived padded input can then be freed above it, leaving
        // one large span available for the encoder on S3.
        let mut tokens = if PATCH_KERNEL == 1
            && s3_layout(self.io)
            && let Ok(packed) = image.token_rows(n, 1)
        {
            drop(image);
            let mut y = self.point(&packed, EMBED)?;
            for row in y.data.chunks_exact_mut(n) {
                row[h * w + 1..].fill(0.);
            }
            y
        } else {
            let patches = self.conv(&image, EMBED, PATCH_KERNEL, PATCH_KERNEL, 0, true)?;
            drop(image);
            patches.token_rows(n, 1)?
        };
        let cls = self.vector(EMBED)?;
        let cls_pos = self.vector(EMBED)?;
        let pos_grid = 37;
        let at = self.take(pos_grid * pos_grid * EMBED)?;
        for c in 0..EMBED {
            tokens.data[c * n] = cls[c] + cls_pos[c];
        }
        // Bicubic DINOv2 position embeddings, sampled from the original
        // 37×37 grid at this input's patch size. Fetch only the required rows.
        let native_grid = h == pos_grid && w == pos_grid;
        let mut row = if native_grid {
            Vec::new()
        } else {
            zeros(pos_grid * EMBED)?
        };
        let mut positions = zeros(w * EMBED)?;
        for y in 0..h {
            if native_grid {
                // At the trained grid every bicubic coordinate is integral.
                // A single sequential read supplies all exact position vectors.
                self.read(at + (y * w * EMBED * 4) as u64, &mut positions)?;
            } else {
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
            }
            for x in 0..w {
                let patch = y * w + x;
                for c in 0..EMBED {
                    tokens.data[c * n + 1 + patch] += positions[x * EMBED + c];
                }
            }
        }
        Ok(tokens)
    }

    fn scaled_residual(&mut self, x: &mut Map, increment: Map) -> Result<()> {
        let scale = self.vector(EMBED)?;
        x.add_scaled_tile(self.io, 0, x.image.width, &increment.data, &scale);
        Ok(())
    }

    fn transformer(&mut self, x: &mut Map, tokens: usize) -> Result<()> {
        self.io.phase(c"projection");
        let n = x.image.width;
        let norm = self.norm_params()?.apply(self.io, x)?;
        let q = self.point(&norm, EMBED)?;
        let k = self.point(&norm, EMBED)?;
        let mut v = self.point(&norm, EMBED)?;
        let mut attended = Map::new(EMBED, 1, n)?;
        self.io.phase(c"attention");
        attention::run(self.io, &q, &k, &mut v, &mut attended.data, tokens, &mut [])?;
        drop((q, k, v, norm));
        self.io.phase(c"projection");
        let projected = self.point(&attended, EMBED)?;
        drop(attended);
        self.scaled_residual(x, projected)?;
        self.io.phase(c"feed_forward");
        let norm = self.norm_params()?.apply(self.io, x)?;
        let mut mlp = self.point(&norm, EMBED * 4)?;
        drop(norm);
        gelu(self.io, &mut mlp.data);
        let projected = self.point(&mlp, EMBED)?;
        self.scaled_residual(x, projected)
    }

    #[cfg(test)]
    fn reassemble(&mut self, x: &Map, stage: usize) -> Result<Map> {
        let c = [48, 96, 192, 384][stage];
        let projected = self.point(x, c)?;
        self.reassemble_projected(&projected, stage)
    }

    fn reassemble_projected(&mut self, projected: &Map, stage: usize) -> Result<Map> {
        let c = projected.image.channels;
        let resized = match stage {
            0 | 1 => {
                let f = if stage == 0 { 4 } else { 2 };
                let subpixels = self.point(projected, c * f * f)?;
                let (h, w) = (projected.image.height, projected.image.width);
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
            2 => return self.conv(projected, 64, 3, 1, 1, false),
            _ => self.conv(projected, c, 3, 2, 1, true)?,
        };
        self.conv(&resized, 64, 3, 1, 1, false)
    }

    fn residual_conv(&mut self, x: &Map) -> Result<Map> {
        let mut preactivated = Map::new(64, x.image.height, x.image.width)?;
        for (dst, &src) in preactivated.data.iter_mut().zip(x.data.iter()) {
            *dst = src.max(0.0);
        }
        let mut t = self.conv(&preactivated, 64, 3, 1, 1, true)?;
        drop(preactivated);
        t.relu();
        let mut y = self.conv(&t, 64, 3, 1, 1, true)?;
        y.add(x)?;
        Ok(y)
    }

    fn depth(&mut self, input: Map) -> Result<Map> {
        use pyramid::{LAYERS, Pyramid};
        let h = input.image.height / PATCH_KERNEL;
        let w = input.image.width / PATCH_KERNEL;
        let budget = self.io.external_ram_bytes();
        // At 37x37 the resident encoder holds six padded 384-channel maps,
        // 208 skip channels and at most 56 score rows (under 14 MiB).
        // The row pipeline keeps the decoder below that peak. On smaller
        // grids the full-map plan can also fit in less than 16 MiB.
        let full_maps = h * w * 64 * 4 * 4 * 4 * 4 + w * 52 * 1024 + 512 * 1024;
        let spill = budget < full_maps.min(16 << 20);
        self.io.phase(c"embedding");
        let mut x = self.embeddings(input)?;
        let norm = self.norm_params()?;
        let mut pyramid = Pyramid::plan(self)?;
        for layer in 1..=LAYERS {
            if spill {
                self.transformer_bounded(&mut x, h * w + 1)?;
            } else {
                self.transformer(&mut x, h * w + 1)?;
            }
            if layer % 3 == 0 {
                self.io.phase(c"skip");
                let mut patch = norm.apply_range(self.io, &x, 1..1 + h * w)?;
                patch.image.height = h;
                patch.image.width = w;
                if layer == LAYERS {
                    x.data = FeatureValues::default();
                }
                pyramid.capture(self, layer / 3 - 1, patch, spill)?;
            }
        }
        self.io.phase(c"depth_head");
        if self.pos != pyramid.encoder_end {
            return Err(Error::Format);
        }
        self.pos = pyramid.fusion;
        if h * w >= 512 && budget >= 8 << 20 {
            let step = if spill { 8 } else { 28 };
            match self.stream_head(&pyramid, Some(step)) {
                Err(Error::Memory) => self.pos = pyramid.fusion,
                other => return other,
            }
        }
        if spill {
            self.disk_head(h, w, &pyramid)
        } else {
            self.stream_head(&pyramid, None)
        }
    }

    #[cfg(test)]
    fn resident_head(&mut self, h: usize, w: usize, mut taps: Vec<Map>) -> Result<Map> {
        for (i, tap) in taps.iter_mut().enumerate() {
            *tap = self.reassemble(tap, i)?;
        }
        let mut fused = taps.pop().ok_or(Error::Shape)?;
        for stage in 0..4 {
            if stage > 0 {
                let skip = self.residual_conv(&taps.pop().ok_or(Error::Shape)?)?;
                fused.add(&skip)?;
            }
            fused = self.residual_conv(&fused)?;
            if let Some(next) = taps.last() {
                let resized = bilinear(self.io, &fused, next.image.height, next.image.width)?;
                drop(fused);
                fused = self.point(&resized, 64)?;
            } else {
                return self.output_head(fused, h, w);
            }
        }
        Err(Error::Shape)
    }
}

struct Norm {
    bias: Vec<f32>,
    weight: Vec<f32>,
}

impl Norm {
    fn apply(&self, io: &impl ModelIo, x: &Map) -> Result<Map> {
        self.apply_range(io, x, 0..x.image.width)
    }

    fn apply_range(
        &self,
        io: &impl ModelIo,
        x: &Map,
        tokens: core::ops::Range<usize>,
    ) -> Result<Map> {
        let mut y = Map::new(EMBED, 1, tokens.len())?;
        self.fill(io, x, tokens, &mut y.data);
        Ok(y)
    }

    fn fill(&self, io: &impl ModelIo, x: &Map, tokens: core::ops::Range<usize>, out: &mut [f32]) {
        let n = tokens.len();
        let pitch = x.image.width;
        let executor = io.planes();
        // The first two destination channels hold the statistics until all
        // other channels have used them. Visit adjacent tokens together and
        // reduce across channels in their original order for each token.
        let (means, rest) = out.split_at_mut(n);
        let (inv, features) = rest.split_at_mut(n);
        executor.for_ranges(means, EMBED * n, &mut || {}, &|first, mean| {
            mean.fill(-0.);
            let at = tokens.start + first;
            for row in x.data.chunks_exact(pitch) {
                for (s, &v) in mean.iter_mut().zip(&row[at..]) {
                    *s += v;
                }
            }
            for s in mean {
                *s /= EMBED as f32;
            }
        });
        executor.for_ranges(inv, 2 * EMBED * n, &mut || {}, &|first, variance| {
            variance.fill(-0.);
            let at = tokens.start + first;
            for row in x.data.chunks_exact(pitch) {
                for ((s, &v), &m) in variance.iter_mut().zip(&row[at..]).zip(&means[first..]) {
                    let d = v - m;
                    *s += d * d;
                }
            }
            for s in variance {
                *s = 1.0 / libm::sqrtf(*s / EMBED as f32 + 1e-6);
            }
        });
        let normalize = |c: usize, v: f32, mean: f32, scale: f32| {
            (v - mean) * scale * self.weight[c] + self.bias[c]
        };
        executor.for_each(features, n, n * 2, &mut || {}, &|i, dst| {
            let c = i + 2;
            let src = &x.data[c * pitch + tokens.start..][..n];
            for (((y, &v), &m), &s) in dst.iter_mut().zip(src).zip(means.iter()).zip(inv.iter()) {
                *y = normalize(c, v, m, s);
            }
        });
        for (i, token) in tokens.enumerate() {
            let (m, s) = (means[i], inv[i]);
            means[i] = normalize(0, x.data[token], m, s);
            inv[i] = normalize(1, x.data[pitch + token], m, s);
        }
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
        || [sw, sh].iter().any(|x| !(1..=4096).contains(x))
    {
        return Err(Error::Shape);
    }
    let bytes = sw * sh * 3;
    if io.len(1)? != 24 + bytes as u64 {
        return Err(Error::Format);
    }
    // Bilinear input sampling needs at most two adjacent source scanlines.
    // Keep their physical row IDs so overlapping requests fetch each row once.
    let pitch = sw * 3;
    let mut rgb = zeros(2 * pitch)?;
    let mut cached = [usize::MAX; 2];
    let (rows, cols) = (nh / PACK_SIDE, nw / PACK_SIDE);
    let mut x = Map::new(3 * PACK_SIDE * PACK_SIDE, rows, cols)?;
    let columns = resize::axes(nw, |j| Axis::new(sw, nw, j, false))?;
    // These are the exact FP32 quotients used by the four bilinear taps.
    static UNIT: [f32; 256] = {
        let mut values = [0.; 256];
        let mut i = 0;
        while i < values.len() {
            values[i] = i as f32 / 255.;
            i += 1;
        }
        values
    };
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    for y in 0..nh {
        let ay = Axis::new(sh, nh, y, false);
        for row in [ay.lo, ay.hi] {
            let slot = row % 2;
            if cached[slot] != row {
                io.read(
                    1,
                    (24 + row * pitch) as u64,
                    &mut rgb[slot * pitch..][..pitch],
                )?;
                cached[slot] = row;
            }
        }
        let top = &rgb[ay.lo % 2 * pitch..][..pitch];
        let bottom = &rgb[ay.hi % 2 * pitch..][..pitch];
        for (j, ax) in columns.iter().enumerate() {
            let patch = y / PACK_SIDE * cols + j / PACK_SIDE;
            let tap = (y % PACK_SIDE) * PACK_SIDE + j % PACK_SIDE;
            let first = tap * (rows * cols) + patch;
            for c in 0..3 {
                let sample = |row: &[u8]| {
                    ax.mix(
                        UNIT[row[ax.lo * 3 + c] as usize],
                        UNIT[row[ax.hi * 3 + c] as usize],
                    )
                };
                let v = ay.mix(sample(top), sample(bottom));
                x.data[c * nh * nw + first] = (v - mean[c]) / std[c];
            }
        }
    }
    Ok((x, sh, sw))
}

/// Read file 0 (FP32 model) and file 1 (RGB8 image). Write file 2 as a
/// little-endian FP32 relative or metric depth at the source image's resolution.
pub fn run(io: &mut impl ModelIo) -> Result<()> {
    // Open the weight stream before allocating the large RGB tensor.
    // Its file buffer lives for the request and could split the free space.
    let mut magic = [0; 8];
    io.read(0, 0, &mut magic)?;
    let (pos, max_depth) = match &magic {
        b"NDPTH001" => (8, None),
        b"NDPTH002" => {
            let mut raw = [0; 4];
            io.read(0, 8, &mut raw)?;
            let limit = f32::from_le_bytes(raw);
            if !limit.is_finite() || limit <= 0. {
                return Err(Error::Format);
            }
            (12, Some(limit))
        }
        _ => return Err(Error::Format),
    };
    let end = io.len(0)?;
    let (x, h, w) = input(io)?;
    let mut model = Model { io, pos, end };
    let mut depth = model.depth(x)?;
    if model.pos != end {
        return Err(Error::Format);
    }
    match max_depth {
        Some(limit) => {
            for value in depth.data.iter_mut() {
                *value = nomi::sigmoid(*value) * limit;
            }
        }
        None => depth.relu(),
    }
    io.phase(c"output");
    resize_depth(io, &depth, h, w)
}

#[cfg(test)]
struct TestIo(usize);

#[test]
fn resized_rgb_patches_match_rectangular_spatial_convolution() {
    struct Rgb(Vec<u8>);
    impl ModelIo for Rgb {
        fn len(&mut self, file: u32) -> Result<u64> {
            assert_eq!(file, 1);
            Ok(self.0.len() as u64)
        }
        fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<()> {
            assert_eq!(file, 1);
            out.copy_from_slice(&self.0[offset as usize..][..out.len()]);
            Ok(())
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
            Err(Error::Io)
        }
    }

    let (w, h) = (3 * PATCH, 2 * PATCH);
    let mut bytes = b"NDRGB001".to_vec();
    for n in [w, h, w, h] {
        bytes.extend_from_slice(&(n as u32).to_le_bytes());
    }
    let mut chw = Map::new(3, h, w).unwrap();
    for i in 0..w * h {
        for c in 0..3 {
            let byte = ((i * 37 + c * 83) % 251) as u8;
            bytes.push(byte);
            chw.data[c * w * h + i] =
                (f32::from(byte) / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
        }
    }
    let (packed, sh, sw) = input(&mut Rgb(bytes)).unwrap();
    assert_eq!((sh, sw, packed.data.len()), (h, w, chw.data.len()));
    let bias = [0.125, -0.9, 0.04, -0.75];
    let weights: Vec<_> = (0..bias.len() * 3 * PATCH * PATCH)
        .map(|i| (i * 41 % 311) as f32 / 91. - 1.5)
        .collect();
    let project = |x: Map, k| {
        let shape = conv::Conv2d::new(x.image, bias.len(), [k; 2], [k; 2], [0; 2], 1).unwrap();
        let mut out = [0.; 4 * 2 * 3];
        conv::Layer::fp32(shape, &weights, &bias, false)
            .unwrap()
            .run(&x.data, &mut out)
            .unwrap();
        out.map(f32::to_bits)
    };
    assert_eq!(project(chw, PATCH), project(packed, PATCH_KERNEL));
}

#[cfg(test)]
impl ModelIo for TestIo {
    fn external_ram_bytes(&self) -> usize {
        self.0
    }
    fn len(&mut self, _: u32) -> Result<u64> {
        Err(Error::Io)
    }
    fn read(&mut self, _: u32, _: u64, _: &mut [u8]) -> Result<()> {
        Err(Error::Io)
    }
    fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
        Err(Error::Io)
    }
}

#[test]
fn channel_sweeps_match_per_token_normalization_and_scaled_residuals() {
    let mut x = Map::new(EMBED, 1, 1370).unwrap();
    let pitch = x.image.width;
    for (i, v) in x.data.iter_mut().enumerate() {
        *v = match i % pitch {
            0 => -0.0,
            63 => 1.5,
            _ => ((i * 17 + i / 29) % 743) as f32 / 113.0 - 3.0,
        };
    }
    let norm = Norm {
        weight: (0..EMBED).map(|i| i as f32 / 127. - 1.).collect(),
        bias: (0..EMBED).map(|i| (i % 13) as f32 / 7.).collect(),
    };
    let io = TestIo(8);
    let mut expected = x.data.to_vec();
    for tokens in [0..1, 1..65, 1344..1370, 0..1370] {
        let n = tokens.len();
        let y = norm.apply_range(&io, &x, tokens.clone()).unwrap();
        for (i, token) in tokens.clone().enumerate() {
            let values = || x.data[token..].iter().step_by(pitch).copied();
            let mean = values().sum::<f32>() / EMBED as f32;
            let variance = values().map(|v| (v - mean) * (v - mean)).sum::<f32>() / EMBED as f32;
            let inv = 1.0 / libm::sqrtf(variance + 1e-6);
            for (c, v) in values().enumerate() {
                let value = (v - mean) * inv * norm.weight[c] + norm.bias[c];
                assert_eq!(y.data[c * n + i].to_bits(), value.to_bits());
                expected[c * pitch + token] += value * norm.weight[c];
            }
        }
        x.add_scaled_tile(&io, tokens.start, n, &y.data, &norm.weight);
        assert!(
            x.data
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
fn token_rows_keep_leading_and_trailing_padding_out_of_the_grid() {
    let mut x = Map::new(3, 37, 37).unwrap();
    for (i, v) in x.data.iter_mut().enumerate() {
        *v = i as f32 - 145.;
    }
    let n = x.image.height * x.image.width;
    for first in 0..=1 {
        let pitch = (first + n).next_multiple_of(8);
        let y = x.token_rows(pitch, first).unwrap();
        for (src, dst) in x.data.chunks_exact(n).zip(y.data.chunks_exact(pitch)) {
            assert!(dst[..first].iter().all(|&v| v == 0.));
            assert_eq!(&dst[first..][..n], src);
            assert!(dst[first + n..].iter().all(|&v| v == 0.));
        }
    }
}
