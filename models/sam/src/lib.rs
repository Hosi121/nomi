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

mod mask;

const CONV: u32 = 1;
const ADD: u32 = 2;
const CAT: u32 = 3;
const HALF: u32 = 4;
const POOL: u32 = 5;
const NEAREST: u32 = 6;
const SHUFFLE: u32 = 7;
const HEADER: usize = 56;
const TENSOR_LIMIT: usize = 512 * 1024;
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

fn input(io: &mut impl ModelIo, side: usize) -> Result<(Tensor, Vec<[u32; 2]>), Error> {
    let mut head = [0u8; 12];
    io.read(1, 0, &mut head)?;
    if word(&head, 8) != side {
        return Err(Error::Shape);
    }
    let (start, count) = match &head[..8] {
        b"SAMRGB01" => (12, 1u32),
        b"SAMRGB02" => {
            let mut raw = [0u8; 4];
            io.read(1, 12, &mut raw)?;
            (16, u32::from_le_bytes(raw))
        }
        _ => return Err(Error::Format),
    };
    let rgb_at = start + u64::from(count) * 8;
    if count == 0 || io.len(1)? != rgb_at + (3 * side * side) as u64 {
        return Err(Error::Format);
    }
    let mut points = filled(count as usize, [0u32; 2])?;
    io.read(1, start, bytemuck::cast_slice_mut(&mut points))?;
    if points.iter().flatten().any(|&x| x as usize >= side) {
        return Err(Error::Format);
    }
    let mut t = Tensor::new(3, side)?;
    let mut rgb = filled(t.values.len(), 0u8)?;
    io.read(1, rgb_at, &mut rgb)?;
    for (c, plane) in t.values.chunks_exact_mut(side * side).enumerate() {
        for (out, pixel) in plane.iter_mut().zip(rgb.chunks_exact(3)) {
            *out = f32::from(pixel[c]) / 255.;
        }
    }
    Ok((t, points))
}

struct WeightReader<'a, I> {
    io: &'a mut I,
    start: u64,
    end: u64,
    native: bool,
    tile: Vec<f32>,
}

impl<I: ModelIo> WeightReader<'_, I> {
    fn convolution(&mut self, a: &Tensor, op: Record) -> Result<Tensor, Error> {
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
        let mut out = Tensor::new(channels, a.side.div_ceil(stride))?;
        let row = a.channels * k * k;
        let bias_at = self.start + u64::from(position);
        let scale_at = bias_at + (channels * 4) as u64;
        let scales = if storage == 2 { channels } else { 0 };
        let weights_at = scale_at + (scales * 4) as u64;
        let item_bytes = if storage == 0 { 4 } else { 2 };
        let size = row as u64 * channels as u64 * item_bytes;
        if weights_at + size > self.end || row > self.tile.len() {
            return Err(Error::Format);
        }
        let mut bias = filled(channels, 0f32)?;
        self.io
            .read(0, bias_at, bytemuck::cast_slice_mut(&mut bias))?;
        let mut scale = filled(scales, 0f32)?;
        if !scale.is_empty() {
            self.io
                .read(0, scale_at, bytemuck::cast_slice_mut(&mut scale))?;
        }
        let block = self.tile.len() / row;
        let plane = out.side * out.side;
        for first in (0..channels).step_by(block) {
            let count = (channels - first).min(block);
            let bank = &mut self.tile[..count * row];
            let offset = weights_at + (first * row) as u64 * item_bytes;
            if storage == 0 {
                self.io.read(0, offset, bytemuck::cast_slice_mut(bank))?;
            } else {
                nomi_model_io::binary16::read(self.io, 0, offset, bank)?;
                if storage == 2 {
                    for (filter, &factor) in bank.chunks_exact_mut(row).zip(&scale[first..]) {
                        for w in filter {
                            *w *= factor;
                        }
                    }
                }
            }
            let shape = Conv2d::new(a.image(), count, [k; 2], [stride; 2], [k / 2; 2], 1)
                .map_err(|_| Error::Shape)?;
            let conv = Layer::fp32(shape, bank, &bias[first..first + count], silu != 0)
                .map_err(|_| Error::Shape)?;
            conv.run_scheduled(
                &a.values,
                &mut out.values[first * plane..(first + count) * plane],
                self.io.planes(),
            )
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

/// Runs the image network once. Writes one row-major binary mask per point,
/// in input order, at the network input resolution.
pub fn run(io: &mut impl ModelIo) -> Result<(), Error> {
    if !cfg!(target_endian = "little") {
        return Err(Error::Format);
    }
    let mut head = [0u8; HEADER];
    io.read(0, 0, &mut head)?;
    let side = word(&head, 8);
    let operations = word(&head, 12);
    let native = &head[..8] == b"NOMISAM2";
    if (!native && &head[..8] != b"NOMISAM1")
        || !matches!(side, 32 | 64 | 96 | 128)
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
    let (image, points) = input(io, side)?;
    let mut bank = Vec::new();
    bank.try_reserve_exact(operations + 1)
        .map_err(|_| Error::Memory)?;
    bank.push(Some(image));
    let end = io.len(0)?;
    let mut weights = WeightReader {
        io,
        start: (HEADER + operations * size_of::<Record>()) as u64,
        end,
        native,
        tile: filled(16384, 0.)?,
    };
    for op in plan {
        let [code, a, b, half, ..] = op;
        let a = tensor(&bank, a)?;
        let value = match code {
            CONV => weights.convolution(a, op)?,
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
        };
        for &id in operands(&op) {
            uses[id as usize] -= 1;
            if uses[id as usize] == 0 {
                bank[id as usize] = None;
            }
        }
        bank.push(Some(value));
    }
    let proto = tensor(&bank, outputs[0])?;
    mask::write(io, &bank, &outputs[1..], proto, side, &points)
}

fn operands(op: &Record) -> &[u32] {
    if matches!(op[0], ADD | CAT) {
        &op[1..3]
    } else {
        &op[1..2]
    }
}
