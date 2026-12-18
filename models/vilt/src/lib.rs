//! ViLT-B/32 visual question answering with a streamed VQAv2 checkpoint.
#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use nomi::{Image, attention, conv};
use nomi_model_io::{Error, FeatureValues, ModelIo};

const D: usize = 768;
const LABELS: usize = 3129;
const PATCH: usize = 32;
const TEXT_VOCAB: usize = 30522;
const MAX_TEXT: usize = 40;
// Six 768-channel projections at this extent occupy 5.625 MiB. Separate
// attention heads reuse a small pack/unpack buffer on the 8 MiB ESP32-S3.
const MAX_BATCH_TOKENS: usize = 320;
type Result<T> = core::result::Result<T, Error>;

fn zeros<T: Default + Clone>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Memory)?;
    v.resize(n, T::default());
    Ok(v)
}

fn u32le(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes.try_into().unwrap()) as usize
}

struct Input {
    width: usize,
    height: usize,
    ids: Vec<u32>,
    text_lengths: Vec<usize>,
    batch: bool,
    rgb: Vec<u8>,
}

impl Input {
    fn read(io: &mut impl ModelIo) -> Result<Self> {
        let mut header = [0; 20];
        io.read(1, 0, &mut header)?;
        let batch = match &header[..8] {
            b"VQAIMAGE" => false,
            b"VQABAT01" => true,
            _ => return Err(Error::Format),
        };
        let width = u32le(&header[8..12]);
        let height = u32le(&header[12..16]);
        let field = u32le(&header[16..20]);
        let pixels = width.checked_mul(height).ok_or(Error::Shape)?;
        if pixels == 0
            || pixels > PATCH * PATCH * 200
            || !width.is_multiple_of(PATCH)
            || !height.is_multiple_of(PATCH)
        {
            return Err(Error::Shape);
        }
        let vision_tokens = pixels / (PATCH * PATCH) + 1;
        let count = if batch { field } else { 1 };
        if count == 0 || count > MAX_BATCH_TOKENS / (vision_tokens + 1) {
            return Err(Error::Shape);
        }
        let mut ids = Vec::new();
        let mut text_lengths = zeros(count)?;
        let mut at = 20u64;
        for length in &mut text_lengths {
            let len = if batch {
                let mut word = [0; 4];
                io.read(1, at, &mut word)?;
                at += 4;
                u32le(&word)
            } else {
                field
            };
            if !(1..=MAX_TEXT).contains(&len)
                || ids.len() + len + vision_tokens * count > MAX_BATCH_TOKENS
            {
                return Err(Error::Shape);
            }
            *length = len;
            let start = ids.len();
            ids.try_reserve_exact(len).map_err(|_| Error::Memory)?;
            ids.resize(start + len, 0u32);
            io.read(1, at, bytemuck::cast_slice_mut(&mut ids[start..]))?;
            at += (4 * len) as u64;
        }
        if ids.iter().any(|&id| id as usize >= TEXT_VOCAB) || io.len(1)? != at + (3 * pixels) as u64
        {
            return Err(Error::Format);
        }
        let mut rgb = zeros(3 * pixels)?;
        io.read(1, at, &mut rgb)?;
        Ok(Self {
            width,
            height,
            ids,
            text_lengths,
            batch,
            rgb,
        })
    }
}

// Activations are channel-major with independent patch/text positions contiguous.
// A streamed linear layer is a Nomi 1x1 convolution over those positions.
struct Model<'a, I> {
    io: &'a mut I,
    offset: u64,
    end: u64,
}

impl<I: ModelIo> Model<'_, I> {
    fn take(&mut self, n: usize) -> Result<u64> {
        let start = self.offset;
        self.offset = self.offset.checked_add(4 * n as u64).ok_or(Error::Format)?;
        if self.offset > self.end {
            return Err(Error::Format);
        }
        Ok(start)
    }

    fn floats(&mut self, n: usize) -> Result<Vec<f32>> {
        let at = self.take(n)?;
        let mut v = zeros(n)?;
        self.io.read(0, at, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    }

    fn linear(&mut self, x: &[f32], n: usize, out: usize) -> Result<FeatureValues> {
        let dim = x.len() / n;
        let bias = self.floats(out)?;
        let workers = if self.io.planes().parallelism(out, dim * n) > 1 {
            2
        } else {
            1
        };
        // Each P4 worker accumulates four projection rows in registers. For a
        // 3,072-wide MLP this needs eight rows (96 KiB) to occupy both cores.
        let group = workers * conv::pointwise_row_group(dim, n);
        let block = ((16_384 / dim / group).max(1) * group).min(out);
        let mut weights: Vec<f32> = zeros(block * dim)?;
        let mut y = FeatureValues::zeros(out * n)?;
        for start in (0..out).step_by(block) {
            let rows = block.min(out - start);
            let w = &mut weights[..rows * dim];
            let off = self.take(w.len())?;
            self.io.read(0, off, bytemuck::cast_slice_mut(w))?;
            let shape = conv::Conv2d::new(
                Image {
                    channels: dim,
                    height: 1,
                    width: n,
                },
                rows,
                [1, 1],
                [1, 1],
                [0, 0],
                1,
            )
            .map_err(|_| Error::Shape)?;
            conv::Layer::fp32(shape, w, &bias[start..start + rows], false)
                .and_then(|l| {
                    l.run_scheduled(x, &mut y[start * n..(start + rows) * n], self.io.planes())
                })
                .map_err(|_| Error::Shape)?;
        }
        Ok(y)
    }

    fn norm(&mut self, x: &[f32], n: usize, eps: f32) -> Result<FeatureValues> {
        let dim = x.len() / n;
        let bias = self.floats(dim)?;
        let weight = self.floats(dim)?;
        let mut dst = FeatureValues::zeros(x.len())?;
        for i in 0..n {
            let mean = x[i..].iter().step_by(n).sum::<f32>() / dim as f32;
            let var = x[i..]
                .iter()
                .step_by(n)
                .map(|v| (v - mean) * (v - mean))
                .sum::<f32>()
                / dim as f32;
            let inv = 1.0 / libm::sqrtf(var + eps);
            for c in 0..dim {
                dst[c * n + i] = ((x[c * n + i] - mean) * inv) * weight[c] + bias[c];
            }
        }
        Ok(dst)
    }

    fn embeddings(&mut self, input: &Input) -> Result<FeatureValues> {
        let n = input.ids.len();
        let words = self.take(TEXT_VOCAB * D)?;
        let positions = self.take(MAX_TEXT * D)?;
        let types = self.take(2 * D)?;
        let mut word: Vec<f32> = zeros(D)?;
        let mut pos: Vec<f32> = zeros(D)?;
        let mut ty: Vec<f32> = zeros(D)?;
        self.io.read(0, types, bytemuck::cast_slice_mut(&mut ty))?;
        let mut text = zeros(n * D)?;
        let mut start = 0;
        for &length in &input.text_lengths {
            let question = &input.ids[start..start + length];
            for (i, &id) in question.iter().enumerate() {
                self.io.read(
                    0,
                    words + 4 * D as u64 * u64::from(id),
                    bytemuck::cast_slice_mut(&mut word),
                )?;
                self.io.read(
                    0,
                    positions + (4 * D * i) as u64,
                    bytemuck::cast_slice_mut(&mut pos),
                )?;
                for c in 0..D {
                    text[c * n + start + i] = (word[c] + ty[c]) + pos[c];
                }
            }
            start += length;
        }
        let text = self.norm(&text, n, 1e-12)?;
        let modality = self.floats(2 * D)?;
        let cls = self.floats(D)?;
        let grid = self.floats(145 * D)?;
        let (w, h) = (input.width / PATCH, input.height / PATCH);
        let p = w * h;
        let mut patches = FeatureValues::zeros(3 * PATCH * PATCH * p)?;
        for y in 0..input.height {
            for x in 0..input.width {
                let patch = (y / PATCH) * w + x / PATCH;
                for c in 0..3 {
                    let i = (c * PATCH + y % PATCH) * PATCH + x % PATCH;
                    patches[i * p + patch] =
                        (f32::from(input.rgb[3 * (y * input.width + x) + c]) / 255.0 - 0.5) * 2.0;
                }
            }
        }
        let visual = self.linear(&patches, p, D)?;
        drop(patches);
        let tokens = n + (1 + p) * input.text_lengths.len();
        // Padding is shared by the whole batch, once at the end of each CHW
        // plane. Softmax still receives only the keys of its own question.
        let stride = if cfg!(target_arch = "xtensa") {
            tokens.next_multiple_of(8)
        } else {
            tokens
        };
        let mut embedded = FeatureValues::zeros(D * stride)?;
        // The trained 12x12 table uses bilinear interpolation with align_corners.
        let axis = |i, extent: usize| {
            let coord = if extent == 1 {
                0.
            } else {
                i as f32 * 11. / (extent - 1) as f32
            };
            let lo = coord as usize;
            (lo, (lo + 1).min(11), coord - lo as f32)
        };
        let mut image_tokens = zeros(p + 1)?;
        for c in 0..D {
            image_tokens[0] = (cls[c] + grid[c]) + modality[D + c];
            let at = |y: usize, x: usize| grid[(1 + y * 12 + x) * D + c];
            for y in 0..h {
                let (y0, y1, dy) = axis(y, h);
                for x in 0..w {
                    let (x0, x1, dx) = axis(x, w);
                    let a = at(y0, x0) * (1. - dx) + at(y0, x1) * dx;
                    let b = at(y1, x0) * (1. - dx) + at(y1, x1) * dx;
                    let j = y * w + x;
                    image_tokens[1 + j] =
                        (visual[c * p + j] + (a * (1. - dy) + b * dy)) + modality[D + c];
                }
            }
            let row = &mut embedded[c * stride..][..tokens];
            let mut pos = 0;
            let mut src = c * n;
            for &length in &input.text_lengths {
                for (out, &word) in row[pos..pos + length]
                    .iter_mut()
                    .zip(&text[src..src + length])
                {
                    *out = word + modality[c];
                }
                row[pos + length..pos + length + 1 + p].copy_from_slice(&image_tokens);
                pos += length + p + 1;
                src += length;
            }
        }
        Ok(embedded)
    }

    fn layer(
        &mut self,
        mut x: FeatureValues,
        lengths: &[usize],
        last: bool,
    ) -> Result<FeatureValues> {
        self.io.phase(c"projection");
        let n = x.len() / D;
        let norm = self.norm(&x, n, 1e-12)?;
        // Only the text CLS query reaches the final answer head in the last layer.
        let rows = if last { lengths.len() } else { n };
        let mut first = FeatureValues::zeros(if last { rows * D } else { 0 })?;
        if last {
            for c in 0..D {
                let mut src = c * n;
                for (j, &length) in lengths.iter().enumerate() {
                    first[c * rows + j] = norm[src];
                    x[c * rows + j] = x[src];
                    src += length;
                }
            }
            x.truncate(D * rows);
        }
        let q = self.linear(if last { &first } else { &norm }, rows, D)?;
        let k = self.linear(&norm, n, D)?;
        let v = self.linear(&norm, n, D)?;
        drop(norm);
        let mut attention_out = FeatureValues::zeros(rows * D)?;
        self.io.phase(c"attention");
        if lengths == [n] {
            let shape = attention::Shape {
                heads: 12,
                depth: 64,
                channels: 64,
                queries: rows,
                keys: n,
            };
            let ex = self.io.planes();
            let mut scratch = zeros(shape.scratch_elements(ex).map_err(|_| Error::Shape)?)?;
            shape
                .run_scheduled(
                    [&q, &k, &v],
                    &mut attention_out,
                    &mut scratch,
                    0.125,
                    ex,
                    &mut || {},
                )
                .map_err(|_| Error::Shape)?;
        } else {
            batch_attention(
                self.io.planes(),
                [&q, &k, &v],
                lengths,
                last,
                &mut attention_out,
            )?;
        }
        drop((q, k, v));
        self.io.phase(c"projection");
        let project = self.linear(&attention_out, rows, D)?;
        drop(attention_out);
        for (a, b) in x.iter_mut().zip(project.iter()) {
            *a += b;
        }
        drop(project);
        self.io.phase(c"feed_forward");
        let norm = self.norm(&x, rows, 1e-12)?;
        let mut hidden = self.linear(&norm, rows, 4 * D)?;
        drop(norm);
        gelu(self.io.planes(), &mut hidden);
        let project = self.linear(&hidden, rows, D)?;
        for (a, b) in x.iter_mut().zip(project.iter()) {
            *a += b;
        }
        Ok(x)
    }
}

// Packed linear projections operate on every token. For attention, one
// question and one 64-channel head at a time are gathered into contiguous
// CHW rows. A key from another question never enters a softmax denominator.
fn batch_attention(
    ex: &dyn conv::PlaneExecutor,
    [q, k, v]: [&[f32]; 3],
    lengths: &[usize],
    last: bool,
    out: &mut [f32],
) -> Result<()> {
    let n = k.len() / D;
    let rows = out.len() / D;
    let largest = *lengths.iter().max().ok_or(Error::Shape)?;
    let max_q = if last { 1 } else { largest };
    let mut qs = zeros(64 * max_q)?;
    let mut ks = zeros(64 * largest)?;
    let mut vs = zeros(64 * largest)?;
    let mut result = zeros(64 * max_q)?;
    let mut qstart = 0;
    let mut kstart = 0;
    for &keys in lengths {
        let queries = if last { 1 } else { keys };
        let shape = attention::Shape {
            heads: 1,
            depth: 64,
            channels: 64,
            queries,
            keys,
        };
        let mut scratch = zeros(shape.scratch_elements(ex).map_err(|_| Error::Shape)?)?;
        let qbuf = &mut qs[..64 * queries];
        let kbuf = &mut ks[..64 * keys];
        let vbuf = &mut vs[..64 * keys];
        let dest = &mut result[..64 * queries];
        for h in 0..12 {
            for c in 0..64 {
                let ch = h * 64 + c;
                qbuf[c * queries..][..queries].copy_from_slice(&q[ch * rows + qstart..][..queries]);
                kbuf[c * keys..][..keys].copy_from_slice(&k[ch * n + kstart..][..keys]);
                vbuf[c * keys..][..keys].copy_from_slice(&v[ch * n + kstart..][..keys]);
            }
            shape
                .run_scheduled(
                    [qbuf, kbuf, vbuf],
                    dest,
                    &mut scratch,
                    0.125,
                    ex,
                    &mut || {},
                )
                .map_err(|_| Error::Shape)?;
            for c in 0..64 {
                out[(h * 64 + c) * rows + qstart..][..queries]
                    .copy_from_slice(&dest[c * queries..][..queries]);
            }
        }
        qstart += queries;
        kstart += keys;
    }
    Ok(())
}

fn gelu(ex: &dyn conv::PlaneExecutor, x: &mut [f32]) {
    let cost = x.len().saturating_mul(16);
    ex.for_ranges(x, cost, &mut || {}, &|_, chunk| {
        for v in chunk {
            *v = 0.5 * *v * (1. + nomi::erf(*v * core::f32::consts::FRAC_1_SQRT_2));
        }
    });
}

/// Input is RGB888 plus WordPiece IDs including CLS/SEP. Output contains the
/// predicted label ID, the 3129 little-endian FP32 logits and the UTF-8 answer.
pub fn run(io: &mut impl ModelIo) -> Result<()> {
    let mut input = Input::read(io)?;
    let end = io.len(0)?;
    let mut magic = [0; 8];
    io.read(0, 0, &mut magic)?;
    if magic != *b"NOMIVQA1" {
        return Err(Error::Format);
    }
    let mut m = Model { io, offset: 8, end };
    m.io.phase(c"embedding");
    let mut x = m.embeddings(&input)?;
    let vision_tokens = input.width / PATCH * (input.height / PATCH) + 1;
    let batch = input.batch;
    let mut lengths = core::mem::take(&mut input.text_lengths);
    drop(input);
    for n in &mut lengths {
        *n += vision_tokens;
    }
    let count = lengths.len();
    for i in 0..12 {
        x = m.layer(x, &lengths, i == 11)?;
    }
    m.io.phase(c"classifier");
    let cls = m.norm(&x, count, 1e-12)?;
    let mut pool = m.linear(&cls, count, D)?;
    for v in pool.iter_mut() {
        *v = libm::tanhf(*v);
    }
    let head = m.linear(&pool, count, 2 * D)?;
    let mut head = m.norm(&head, count, 1e-5)?;
    gelu(m.io.planes(), &mut head);
    let logits = m.linear(&head, count, LABELS)?;
    let offsets = m.take(LABELS + 1)?;
    m.io.phase(c"output");
    let mut at = 0;
    if batch {
        m.io.write(2, 0, b"VQAOUT01")?;
        m.io.write(2, 8, &(count as u32).to_le_bytes())?;
        at = 12;
    }
    let mut scores = zeros(LABELS)?;
    for i in 0..count {
        for (dst, &v) in scores.iter_mut().zip(logits[i..].iter().step_by(count)) {
            *dst = v;
        }
        let mut best = 0;
        for (j, &v) in scores.iter().enumerate() {
            if !v.is_finite() {
                return Err(Error::Format);
            }
            if v > scores[best] {
                best = j;
            }
        }
        let mut range = [0; 8];
        m.io.read(0, offsets + 4 * best as u64, &mut range)?;
        let start = u32le(&range[..4]);
        let stop = u32le(&range[4..]);
        if stop <= start || stop - start > 1024 || m.offset + stop as u64 > end {
            return Err(Error::Format);
        }
        let mut answer = zeros(stop - start)?;
        m.io.read(0, m.offset + start as u64, &mut answer)?;
        core::str::from_utf8(&answer).map_err(|_| Error::Format)?;
        let bytes = 4 + 4 * LABELS + answer.len();
        if batch {
            m.io.write(2, at, &(bytes as u32).to_le_bytes())?;
            at += 4;
        }
        m.io.write(2, at, &(best as u32).to_le_bytes())?;
        m.io.write(2, at + 4, bytemuck::cast_slice(&scores))?;
        m.io.write(2, at + (4 + 4 * LABELS) as u64, &answer)?;
        at += bytes as u64;
    }
    Ok(())
}
