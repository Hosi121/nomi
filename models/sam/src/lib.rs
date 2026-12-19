//! Full FastSAM-s image encoder, proposal heads, and point-selected mask.
//! Convolution reads output-channel tiles from the model file into a bounded buffer.
#![no_std]
extern crate alloc;

use alloc::vec::Vec;
use nomi::{
    Image,
    conv::{Conv2d, Layer},
};
use nomi_model_io::{Error, ModelIo};

mod cache;
mod disk;
mod mask;
mod splits;
mod stem;
mod strips;

pub use cache::{MaskCache, MaskView};
pub use mask::Predictor;

const CONV: u32 = 1;
const ADD: u32 = 2;
const CAT: u32 = 3;
const HALF: u32 = 4;
const POOL: u32 = 5;
const NEAREST: u32 = 6;
const SHUFFLE: u32 = 7;
const HEADER: usize = 56;
// The 640-side stem has 32 × 320 × 320 elements.
const MAX_SIDE: usize = 640;
const FILTER_TILE: usize = 16 * 1024;
const TENSOR_LIMIT: usize = 32 * (MAX_SIDE / 2) * (MAX_SIDE / 2);

fn valid_side(side: usize) -> bool {
    (32..=MAX_SIDE).contains(&side) && side.is_multiple_of(32)
}
type Record = [u32; 8];

fn filled<T: Clone>(size: usize, value: T) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(size).map_err(|_| Error::Memory)?;
    v.resize(size, value);
    Ok(v)
}

fn word(header: &[u8], i: usize) -> usize {
    u32::from_le_bytes(header[i..i + 4].try_into().unwrap()) as usize
}

struct Tensor {
    side: usize,
    channels: usize,
    values: Vec<f32>,
}

impl Tensor {
    fn new(channels: usize, side: usize) -> Result<Self, Error> {
        let n = side
            .checked_mul(side)
            .and_then(|area| area.checked_mul(channels))
            .filter(|&n| (1..=TENSOR_LIMIT).contains(&n))
            .ok_or(Error::Shape)?;
        Ok(Self {
            side,
            channels,
            values: filled(n, 0.)?,
        })
    }

    fn image(&self) -> Image {
        Image {
            width: self.side,
            height: self.side,
            channels: self.channels,
        }
    }
}

struct Input {
    side: usize,
    rgb_at: u64,
}

enum Request {
    Encode(Input),
    Image(Input, Vec<[u32; 2]>),
    Cached {
        side: usize,
        key: u32,
        points: Vec<[u32; 2]>,
    },
}

fn input(io: &mut impl ModelIo) -> Result<Request, Error> {
    if !cfg!(target_endian = "little") {
        return Err(Error::Format);
    }
    let mut head = [0u8; 12];
    io.read(1, 0, &mut head)?;
    let side = word(&head, 8);
    if !valid_side(side) {
        return Err(Error::Shape);
    }
    let rgb_bytes = (3 * side * side) as u64;
    let (start, count, cache) = match &head[..8] {
        b"SAMENC01" => {
            if io.len(1)? != 12 + rgb_bytes {
                return Err(Error::Format);
            }
            return Ok(Request::Encode(Input { side, rgb_at: 12 }));
        }
        b"SAMDEC01" => {
            let mut raw = [0u8; 8];
            io.read(1, 12, &mut raw)?;
            (20, word(&raw, 0) as u32, Some(word(&raw, 4) as u32))
        }
        b"SAMRGB01" => (12, 1u32, None),
        b"SAMRGB02" => {
            let mut raw = [0u8; 4];
            io.read(1, 12, &mut raw)?;
            (16, u32::from_le_bytes(raw), None)
        }
        _ => return Err(Error::Format),
    };
    let rgb_at = start + u64::from(count) * 8;
    if count == 0 || io.len(1)? != rgb_at + if cache.is_none() { rgb_bytes } else { 0 } {
        return Err(Error::Format);
    }
    let mut points = filled(count as usize, [0u32; 2])?;
    io.read(1, start, bytemuck::cast_slice_mut(&mut points))?;
    if points.iter().flatten().any(|&x| x as usize >= side) {
        return Err(Error::Format);
    }
    Ok(match cache {
        Some(key) => Request::Cached { side, key, points },
        None => Request::Image(Input { side, rgb_at }, points),
    })
}

impl Input {
    fn resident_image(&self, io: &mut impl ModelIo) -> Result<Tensor, Error> {
        let mut t = Tensor::new(3, self.side)?;
        let rows = 8.min(self.side);
        let mut reader = stem::RgbRows::new();
        let mut band = filled(3 * rows * self.side, 0.)?;
        let plane = self.side * self.side;
        for y in (0..self.side).step_by(rows) {
            let range = y..(y + rows).min(self.side);
            let n = range.len() * self.side;
            let pixels = &mut band[..3 * n];
            reader.read(io, self, range, pixels)?;
            for (src, dst) in pixels.chunks_exact(n).zip(t.values.chunks_exact_mut(plane)) {
                dst[y * self.side..][..n].copy_from_slice(src);
            }
        }
        Ok(t)
    }
}

struct WeightReader<'a, I> {
    io: &'a mut I,
    start: u64,
    end: u64,
    native: bool,
    tile: Vec<f32>,
}

struct Filters {
    channels: usize,
    row: usize,
    k: usize,
    stride: usize,
    silu: bool,
    weights_at: u64,
    item_bytes: u64,
    bias: Vec<f32>,
    scales: Vec<f32>,
}

impl Filters {
    fn read(&self, io: &mut impl ModelIo, first: usize, bank: &mut [f32]) -> Result<(), Error> {
        let offset = self.weights_at + (first * self.row) as u64 * self.item_bytes;
        if self.item_bytes == 4 {
            io.read(0, offset, bytemuck::cast_slice_mut(bank))?;
        } else {
            nomi_model_io::binary16::read(io, 0, offset, bank)?;
            if !self.scales.is_empty() {
                for (row, &scale) in bank.chunks_exact_mut(self.row).zip(&self.scales[first..]) {
                    for w in row {
                        *w *= scale;
                    }
                }
            }
        }
        Ok(())
    }

    fn layer<'a>(
        &'a self,
        input: Image,
        first: usize,
        bank: &'a [f32],
    ) -> Result<Layer<'a, nomi::conv::Fp32<'a>>, Error> {
        let count = bank.len() / self.row;
        let shape = Conv2d::new(
            input,
            count,
            [self.k; 2],
            [self.stride; 2],
            [self.k / 2; 2],
            1,
        )
        .map_err(|_| Error::Shape)?;
        Layer::fp32(shape, bank, &self.bias[first..first + count], self.silu)
            .map_err(|_| Error::Shape)
    }
}

// A partial dual-core wave can discard the paired 3x3 kernel for the whole
// tile. Keep the original buffer and leave only the last tile short.
fn filter_rows(capacity: usize, channels: usize, wave: usize) -> usize {
    if capacity < channels && capacity >= wave {
        capacity / wave * wave
    } else {
        capacity.min(channels)
    }
}

#[test]
fn complete_filter_groups_keep_the_original_storage_limit() {
    for (inputs, outputs, group, rows) in [
        (128, 128, 4, 12),
        (256, 128, 4, 4),
        (512, 64, 4, 3),
        (64, 3, 4, 3),
        (128, 128, 1, 14),
    ] {
        assert_eq!(
            filter_rows(FILTER_TILE / (inputs * 9), outputs, group),
            rows
        );
    }
    for available in 1..=128 {
        for step in [1, 2, 4, 8] {
            let count = filter_rows(available, 64, step);
            assert!((1..=available.min(64)).contains(&count));
            if available >= step {
                assert!(count.is_multiple_of(step));
            }
        }
    }
}

impl<I: ModelIo> WeightReader<'_, I> {
    fn filters(&mut self, input_channels: usize, op: Record) -> Result<Filters, Error> {
        let [_, _, storage, channels, kernel, stride, silu, position] = op;
        if storage > 2 || (!self.native && storage != 0) {
            return Err(Error::Format);
        }
        let (channels, k, stride) = (channels as usize, kernel as usize, stride as usize);
        if !(1..=1024).contains(&channels)
            || !matches!(k, 1 | 3)
            || !matches!(stride, 1 | 2)
            || silu > 1
        {
            return Err(Error::Shape);
        }
        let row = input_channels * k * k;
        let bias_at = self.start + u64::from(position);
        let scale_at = bias_at + (channels * 4) as u64;
        let scale_count = if storage == 2 { channels } else { 0 };
        let weights_at = scale_at + (scale_count * 4) as u64;
        let item_bytes = if storage == 0 { 4 } else { 2 };
        let size = row as u64 * channels as u64 * item_bytes;
        if weights_at + size > self.end || row > FILTER_TILE {
            return Err(Error::Format);
        }
        let mut bias = filled(channels, 0f32)?;
        self.io
            .read(0, bias_at, bytemuck::cast_slice_mut(&mut bias))?;
        let mut scales = filled(scale_count, 0f32)?;
        if !scales.is_empty() {
            self.io
                .read(0, scale_at, bytemuck::cast_slice_mut(&mut scales))?;
        }
        Ok(Filters {
            channels,
            row,
            k,
            stride,
            silu: silu != 0,
            weights_at,
            item_bytes,
            bias,
            scales,
        })
    }

    fn convolution(
        &mut self,
        a: &Tensor,
        right: Option<&Tensor>,
        op: Record,
    ) -> Result<Tensor, Error> {
        let mut image = a.image();
        if let Some(b) = right {
            if a.side != b.side {
                return Err(Error::Shape);
            }
            image.channels += b.channels;
        }
        let filter = self.filters(image.channels, op)?;
        let mut out = Tensor::new(filter.channels, a.side.div_ceil(filter.stride))?;
        let plane = out.side * out.side;
        let capacity = self.tile.len() / filter.row;
        let width = if filter.k == 3 && cfg!(target_arch = "riscv32") && out.side >= 8 {
            2
        } else if filter.k == 1 {
            nomi::conv::pointwise_row_group(image.channels, plane)
        } else {
            1
        };
        let workers = self
            .io
            .planes()
            .parallelism(capacity, plane.saturating_mul(filter.row))
            .clamp(1, 2);
        let block = filter_rows(capacity, filter.channels, workers * width);
        for first in (0..filter.channels).step_by(block) {
            let count = (filter.channels - first).min(block);
            let bank = &mut self.tile[..count * filter.row];
            filter.read(self.io, first, bank)?;
            let tile = &mut out.values[first * plane..][..count * plane];
            let layer = filter.layer(image, first, bank)?;
            match right {
                Some(b) => layer.project_joined(&a.values, &b.values, tile, self.io.planes()),
                None => layer.run_scheduled(&a.values, tile, self.io.planes()),
            }
            .map_err(|_| Error::Shape)?;
        }
        Ok(out)
    }
}

fn binary(code: u32, a: &Tensor, b: &Tensor) -> Result<Tensor, Error> {
    if a.side != b.side {
        return Err(Error::Shape);
    }
    if code == CAT {
        let mut out = Tensor::new(a.channels + b.channels, a.side)?;
        let (first, last) = out.values.split_at_mut(a.values.len());
        first.copy_from_slice(&a.values);
        last.copy_from_slice(&b.values);
        Ok(out)
    } else {
        if a.channels != b.channels {
            return Err(Error::Shape);
        }
        let mut out = Tensor::new(a.channels, a.side)?;
        for ((out, &x), &y) in out.values.iter_mut().zip(&a.values).zip(&b.values) {
            *out = x + y;
        }
        Ok(out)
    }
}

fn pool(a: &Tensor) -> Result<Tensor, Error> {
    let mut out = Tensor::new(a.channels, a.side)?;
    let side = a.side;
    for (src, dst) in a
        .values
        .chunks_exact(side * side)
        .zip(out.values.chunks_exact_mut(side * side))
    {
        for y in 0..side {
            for x in 0..side {
                let mut max = f32::NEG_INFINITY;
                for row in y.saturating_sub(2)..(y + 3).min(side) {
                    for &v in &src[row * side + x.saturating_sub(2)..row * side + (x + 3).min(side)]
                    {
                        max = max.max(v);
                    }
                }
                dst[y * side + x] = max;
            }
        }
    }
    Ok(out)
}

fn upsample(code: u32, a: &Tensor) -> Result<Tensor, Error> {
    let shuffle = code == SHUFFLE;
    let channels = if shuffle {
        if !a.channels.is_multiple_of(4) {
            return Err(Error::Shape);
        }
        a.channels / 4
    } else {
        a.channels
    };
    let mut out = Tensor::new(channels, a.side * 2)?;
    let plane = a.side * a.side;
    for (c, dst) in out.values.chunks_exact_mut(4 * plane).enumerate() {
        for (y, row) in dst.chunks_exact_mut(out.side).enumerate() {
            for (x, v) in row.iter_mut().enumerate() {
                let channel = if shuffle {
                    c * 4 + (y % 2) * 2 + x % 2
                } else {
                    c
                };
                *v = a.values[channel * plane + (y / 2) * a.side + x / 2];
            }
        }
    }
    Ok(out)
}

fn tensor(bank: &[Option<Tensor>], id: u32) -> Result<&Tensor, Error> {
    bank.get(id as usize)
        .and_then(Option::as_ref)
        .ok_or(Error::Format)
}

fn use_count(count: &mut [u16], id: u32) -> Result<(), Error> {
    let value = count.get_mut(id as usize).ok_or(Error::Format)?;
    *value = value.checked_add(1).ok_or(Error::Format)?;
    Ok(())
}

struct Graph {
    ops: Vec<Record>,
    outputs: [u32; 10],
    native: bool,
    uses: Vec<u16>,
}

fn graph(io: &mut impl ModelIo) -> Result<Graph, Error> {
    if !cfg!(target_endian = "little") {
        return Err(Error::Format);
    }
    let mut head = [0u8; HEADER];
    io.read(0, 0, &mut head)?;
    let preferred_side = word(&head, 8);
    let operations = word(&head, 12);
    let native = &head[..8] == b"NOMISAM2";
    if (!native && &head[..8] != b"NOMISAM1")
        || !valid_side(preferred_side)
        || !(1..=512).contains(&operations)
    {
        return Err(Error::Format);
    }
    let mut plan = filled(operations, [0u32; 8])?;
    io.read(0, HEADER as u64, bytemuck::cast_slice_mut(&mut plan))?;
    let outputs: [u32; 10] = core::array::from_fn(|i| word(&head, 16 + i * 4) as u32);
    let mut uses = filled(operations + 1, 0u16)?;
    for &id in &outputs {
        use_count(&mut uses, id)?;
    }
    for (index, op) in plan.iter().enumerate() {
        for &id in operands(op) {
            use_count(&mut uses[..=index], id)?;
        }
    }
    Ok(Graph {
        ops: plan,
        outputs,
        native,
        uses,
    })
}

pub use disk::inspect_storage;

/// Run a point request against RGB or a saved predictor, or encode an image
/// for later prompts. Mask records contain one byte per pixel in input order.
pub fn run(io: &mut impl ModelIo) -> Result<(), Error> {
    io.phase(c"image");
    match input(io)? {
        Request::Image(image, points) => {
            Predictor::encode(io, image.side, image.rgb_at)?.predict_many(io, &points, 0)
        }
        Request::Encode(image) => {
            let predictor = Predictor::encode(io, image.side, image.rgb_at)?;
            io.phase(c"pack_masks");
            predictor.pack_masks()?.save(io)?;
            Ok(())
        }
        Request::Cached { side, key, points } => {
            let predictor = MaskCache::load(io, key)?;
            if predictor.side() != side {
                return Err(Error::Format);
            }
            predictor.predict_many(io, &points, 0)
        }
    }
}

impl Predictor {
    /// Encode a square RGB888 image in input file 1, starting at `rgb_at`.
    /// The checkpoint in file 0 is needed only during this call. The returned
    /// predictor owns the mask prototypes and the selected proposal weights.
    pub fn encode(io: &mut impl ModelIo, side: usize, rgb_at: u64) -> Result<Self, Error> {
        if !valid_side(side) {
            return Err(Error::Shape);
        }
        let end = rgb_at
            .checked_add((3 * side * side) as u64)
            .ok_or(Error::Shape)?;
        if end > io.len(1)? {
            return Err(Error::Format);
        }
        let request = Input { side, rgb_at };
        io.phase(c"model_plan");
        let mut graph = graph(io)?;
        // In the source FPN a three-branch concatenation keeps at least 48 bytes
        // per input pixel live. Skip the resident attempt when it cannot fit.
        if side * side * 48 <= io.external_ram_bytes() {
            match resident(io, &mut graph, &request) {
                Err(Error::Memory) => {}
                completed => return completed,
            }
        }
        disk::run(io, graph.ops, request, graph.outputs, graph.native)
    }
}

fn resident(io: &mut impl ModelIo, graph: &mut Graph, request: &Input) -> Result<Predictor, Error> {
    let Graph {
        ops: plan,
        outputs,
        native,
        uses,
    } = graph;
    let operations = plan.len();
    let side = request.side;
    io.phase(c"image");
    let mut bank = Vec::new();
    bank.try_reserve_exact(operations + 1)
        .map_err(|_| Error::Memory)?;
    bank.push(Some(request.resident_image(io)?));
    let end = io.len(0)?;
    let mut weights = WeightReader {
        io,
        start: (HEADER + operations * size_of::<Record>()) as u64,
        end,
        native: *native,
        // 18 Ki floats hold 16, 8 and 4 complete rows for a 3x3
        // convolution with 128, 256 and 512 input channels respectively.
        tile: if cfg!(target_arch = "riscv32") {
            filled(18 * 1024, 0.).or_else(|_| filled(FILTER_TILE, 0.))?
        } else {
            filled(FILTER_TILE, 0.)?
        },
    };
    let mut index = 0;
    while index < plan.len() {
        let op = plan[index];
        let [code, a, b, half, ..] = op;
        let a = tensor(&bank, a)?;
        if let Some(chain) = strips::chain(
            &plan[index..],
            index + 1,
            a.image(),
            weights.io.external_ram_bytes(),
            uses.get(index + 1..index + 4) == Some(&[1; 3]),
        ) {
            weights.io.phase(c"prototype_head");
            let out = weights.shuffle_chain(a, chain)?;
            let source = op[1] as usize;
            uses[source] -= 1;
            if uses[source] == 0 {
                bank[source] = None;
            }
            bank.extend([None, None, None, Some(out)]);
            index += 4;
            continue;
        }
        let joined = joined_conv(&plan[index..], index + 1, uses[index + 1] == 1)
            .filter(|conv| conv[4..6] == [1, 1]);
        weights.io.phase(op_phase(joined.unwrap_or(op)));
        let value = if let Some(conv) = joined {
            weights.convolution(a, Some(tensor(&bank, b)?), conv)?
        } else {
            match code {
                CONV => weights.convolution(a, None, op)?,
                ADD | CAT => binary(code, a, tensor(&bank, b)?)?,
                HALF => {
                    if !a.channels.is_multiple_of(2) || half > 1 {
                        return Err(Error::Shape);
                    }
                    let mut out = Tensor::new(a.channels / 2, a.side)?;
                    let n = out.values.len();
                    let i = half as usize * n;
                    out.values.copy_from_slice(&a.values[i..i + n]);
                    out
                }
                POOL => pool(a)?,
                NEAREST | SHUFFLE => upsample(code, a)?,
                _ => return Err(Error::Format),
            }
        };
        for &id in operands(&op) {
            uses[id as usize] -= 1;
            if uses[id as usize] == 0 {
                bank[id as usize] = None;
            }
        }
        if joined.is_some() {
            bank.push(None);
            index += 1;
        }
        bank.push(Some(value));
        index += 1;
    }
    drop(weights);
    io.phase(c"proposals");
    Predictor::from_heads(bank, outputs, side)
}

fn joined_conv(ops: &[Record], id: usize, private: bool) -> Option<Record> {
    let [join, conv, rest @ ..] = ops else {
        return None;
    };
    (join[0] == CAT
        && conv[0] == CONV
        && conv[1] as usize == id
        && private
        && rest.first().is_none_or(|next| next[0] != SHUFFLE))
    .then_some(*conv)
}

fn operands(op: &Record) -> &[u32] {
    if matches!(op[0], ADD | CAT) {
        &op[1..3]
    } else {
        &op[1..2]
    }
}

fn op_phase(op: Record) -> &'static core::ffi::CStr {
    match (op[0], op[4]) {
        (CONV, 1) => c"conv_1x1",
        (CONV, _) => c"conv_3x3",
        (POOL, _) => c"pool",
        _ => c"tensor_moves",
    }
}
