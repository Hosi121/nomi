//! Plan scratch offsets by last use and stream high-resolution graph activations in row bands.
use super::{
    ADD, CAT, CONV, Error, HALF, HEADER, Image, ModelIo, NEAREST, POOL, Record, SHUFFLE,
    TENSOR_LIMIT, Tensor, Vec, WeightReader, filled, mask, operands, strips::Bank,
};
use core::ops::Range;
use nomi::conv::Conv2d;
use nomi_model_io::bands::RowFile;

const ROWS: usize = 8;

#[derive(Clone, Copy)]
struct Slot {
    disk: RowFile,
    end: u64,
    last_use: usize,
}

fn shape(op: Record, maps: &[Slot]) -> Result<Image, Error> {
    let [code, a, b, c, kernel, stride, ..] = op;
    let input = maps[a as usize].disk.image;
    let mut image = input;
    match code {
        CONV => {
            if !matches!(kernel, 1 | 3) || !matches!(stride, 1 | 2) || !(1..=1024).contains(&c) {
                return Err(Error::Shape);
            }
            image = Conv2d::new(
                input,
                c as usize,
                [kernel as usize; 2],
                [stride as usize; 2],
                [(kernel / 2) as usize; 2],
                1,
            )
            .map_err(|_| Error::Shape)?
            .output();
        }
        ADD | CAT => {
            let source = maps[b as usize].disk.image;
            if input.width != source.width
                || input.height != source.height
                || (code == ADD && input.channels != source.channels)
            {
                return Err(Error::Shape);
            }
            if code == CAT {
                image.channels = input
                    .channels
                    .checked_add(source.channels)
                    .ok_or(Error::Shape)?;
            }
        }
        HALF => {
            if !input.channels.is_multiple_of(2) || c > 1 {
                return Err(Error::Shape);
            }
            image.channels /= 2;
        }
        NEAREST | SHUFFLE => {
            if code == SHUFFLE {
                if !input.channels.is_multiple_of(4) {
                    return Err(Error::Shape);
                }
                image.channels /= 4;
            }
            image.width = image.width.checked_mul(2).ok_or(Error::Shape)?;
            image.height = image.width;
        }
        POOL => {}
        _ => return Err(Error::Format),
    }
    if image.elements().map_err(|_| Error::Shape)? > TENSOR_LIMIT {
        return Err(Error::Shape);
    }
    Ok(image)
}

fn layout(input: Image, plan: &[Record], outputs: &[u32; 10]) -> Result<Vec<Slot>, Error> {
    let mut last = filled(plan.len() + 1, 0usize)?;
    for (index, op) in plan.iter().enumerate() {
        for &id in operands(op) {
            last[id as usize] = index + 1;
        }
    }
    for &id in outputs {
        last[id as usize] = plan.len() + 1;
    }
    let mut maps: Vec<Slot> = Vec::new();
    maps.try_reserve_exact(last.len())
        .map_err(|_| Error::Memory)?;
    for (index, last_use) in last.into_iter().enumerate() {
        let image = if index == 0 {
            input
        } else {
            shape(plan[index - 1], &maps)?
        };
        let bytes = image.elements().map_err(|_| Error::Shape)? as u64 * 4;
        let mut base = 0;
        // Every overlap forces the start past that live tensor. An output may
        // reuse an input slot only after the whole consuming operation returns.
        while let Some(slot) = maps
            .iter()
            .find(|s| s.last_use >= index && base < s.end && base + bytes > s.disk.base)
        {
            base = slot.end;
        }
        let end = base + bytes;
        if end > i32::MAX as u64 {
            return Err(Error::Shape);
        }
        maps.push(Slot {
            disk: RowFile {
                file: 3,
                base,
                image,
            },
            end,
            last_use: last_use.max(index),
        });
    }
    Ok(maps)
}

/// Visit the exact byte ranges used by the SD plan. The callback receives the
/// inclusive first/last operation and the half-open file range for each tensor.
pub fn inspect_storage(
    io: &mut impl ModelIo,
    side: usize,
    mut visit: impl FnMut(usize, usize, Range<u64>),
) -> Result<(), Error> {
    if !super::valid_side(side) {
        return Err(Error::Shape);
    }
    let graph = super::graph(io)?;
    let maps = layout(
        Image {
            channels: 3,
            width: side,
            height: side,
        },
        &graph.ops,
        &graph.outputs,
    )?;
    for (index, map) in maps.into_iter().enumerate() {
        visit(index, map.last_use, map.disk.base..map.end);
    }
    Ok(())
}

fn resized<T: Default + Copy>(v: &mut Vec<T>, n: usize) -> Result<&mut [T], Error> {
    if n > v.len() {
        v.try_reserve_exact(n - v.len())
            .map_err(|_| Error::Memory)?;
        v.resize(n, T::default());
    }
    Ok(&mut v[..n])
}

fn read_tensor(io: &mut impl ModelIo, disk: RowFile) -> Result<Tensor, Error> {
    let side = disk.image.width;
    let mut tensor = Tensor::new(disk.image.channels, side)?;
    let n = tensor.channels * ROWS.min(side) * side;
    let mut buffer = filled(n, 0.)?;
    let mut staging = filled(n, 0.)?;
    for y in (0..side).step_by(ROWS) {
        let rows = y..(y + ROWS).min(side);
        let pixels = rows.len() * side;
        let band = &mut buffer[..pixels * tensor.channels];
        disk.read(io, rows, band, &mut staging)?;
        for (dst, src) in tensor
            .values
            .chunks_exact_mut(side * side)
            .zip(band.chunks_exact(pixels))
        {
            dst[y * side..][..pixels].copy_from_slice(src);
        }
    }
    Ok(tensor)
}

/// Normalize RGB directly into the scanline scratch layout.
fn store_input(io: &mut impl ModelIo, input: &super::Input, disk: RowFile) -> Result<(), Error> {
    let width = input.side;
    let capacity = width * 3 * ROWS;
    let mut rgb = filled(capacity, 0u8)?;
    let mut converted = filled(capacity, 0f32)?;
    for y in (0..width).step_by(ROWS) {
        let n = (width - y).min(ROWS) * width * 3;
        let at = (y * width * 3) as u64;
        io.read(1, input.rgb_at + at, &mut rgb[..n])?;
        for (src, dst) in rgb[..n]
            .chunks_exact(3 * width)
            .zip(converted[..n].chunks_exact_mut(3 * width))
        {
            for (c, plane) in dst.chunks_exact_mut(width).enumerate() {
                for (value, pixel) in plane.iter_mut().zip(src.chunks_exact(3)) {
                    *value = f32::from(pixel[c]) / 255.;
                }
            }
        }
        io.write(
            disk.file,
            disk.base + 4 * at,
            bytemuck::cast_slice(&converted[..n]),
        )?;
    }
    Ok(())
}

fn pool(input: &[f32], out: &mut [f32], needed: Range<usize>, rows: Range<usize>, w: usize) {
    for (src, dst) in input
        .chunks_exact(needed.len() * w)
        .zip(out.chunks_exact_mut(rows.len() * w))
    {
        for (y, row) in rows.clone().zip(dst.chunks_exact_mut(w)) {
            for (x, o) in row.iter_mut().enumerate() {
                let mut maximum = f32::NEG_INFINITY;
                for i in y.saturating_sub(2)..(y + 3).min(w) {
                    let start = (i - needed.start) * w;
                    for &v in &src[start + x.saturating_sub(2)..start + (x + 3).min(w)] {
                        maximum = maximum.max(v);
                    }
                }
                *o = maximum;
            }
        }
    }
}

fn upsample(input: &[f32], out: &mut [f32], source: Image, rows: Range<usize>, shuffle: bool) {
    let w = source.width;
    let low = rows.start / 2..rows.end.div_ceil(2);
    let ip = low.len() * w;
    for (c, plane) in out.chunks_exact_mut(rows.len() * 2 * w).enumerate() {
        for (y, row) in rows.clone().zip(plane.chunks_exact_mut(2 * w)) {
            let j = (y / 2 - low.start) * w;
            let ch = if shuffle { c * 4 + y % 2 * 2 } else { c };
            let left = &input[ch * ip + j..][..w];
            let right = if shuffle {
                &input[(ch + 1) * ip + j..][..w]
            } else {
                left
            };
            for ((pair, &l), &r) in row.as_chunks_mut::<2>().0.iter_mut().zip(left).zip(right) {
                *pair = [l, r];
            }
        }
    }
}

impl<I: ModelIo> WeightReader<'_, I> {
    fn disk_op(&mut self, op: Record, maps: &[Slot], out: RowFile) -> Result<(), Error> {
        let [code, a, b, arg, ..] = op;
        let a = maps[a as usize].disk;
        let bank = if code == CONV {
            Some(Bank::load(self, a.image.channels, op)?)
        } else {
            None
        };
        let layer = bank
            .as_ref()
            .map(|k| k.desc.layer(a.image, 0, &k.values))
            .transpose()?;
        let w = out.image.width;
        let max_rows = ROWS.min(out.image.height);
        let mut result = filled(out.image.channels * w * max_rows, 0.)?;
        let mut input = Vec::new();
        let mut scratch = Vec::new();
        for y in (0..out.image.height).step_by(ROWS) {
            let rows = y..(y + ROWS).min(out.image.height);
            let needed = match code {
                CONV => layer
                    .as_ref()
                    .ok_or(Error::Format)?
                    .shape()
                    .input_rows(rows.clone())
                    .map_err(|_| Error::Shape)?,
                POOL => y.saturating_sub(2)..(rows.end + 2).min(a.image.height),
                SHUFFLE | NEAREST => y / 2..rows.end.div_ceil(2),
                _ => rows.clone(),
            };
            let src = resized(&mut input, needed.len() * a.image.width * a.image.channels)?;
            let dst = &mut result[..rows.len() * w * out.image.channels];
            a.read(
                self.io,
                needed.clone(),
                src,
                resized(&mut scratch, src.len())?,
            )?;
            match code {
                CONV => layer
                    .as_ref()
                    .ok_or(Error::Format)?
                    .run_band_scheduled(src, rows.clone(), dst, self.io.planes())
                    .map_err(|_| Error::Shape)?,
                ADD => {
                    maps[b as usize].disk.read(
                        self.io,
                        rows.clone(),
                        dst,
                        resized(&mut scratch, dst.len())?,
                    )?;
                    for (out, &lhs) in dst.iter_mut().zip(src.iter()) {
                        let rhs = *out;
                        *out = lhs + rhs;
                    }
                }
                CAT => {
                    let (first, second) = dst.split_at_mut(src.len());
                    first.copy_from_slice(src);
                    maps[b as usize].disk.read(
                        self.io,
                        rows.clone(),
                        second,
                        resized(&mut scratch, second.len())?,
                    )?;
                }
                HALF => {
                    let at = arg as usize * dst.len();
                    dst.copy_from_slice(&src[at..][..dst.len()]);
                }
                POOL => pool(src, dst, needed, rows.clone(), a.image.width),
                NEAREST | SHUFFLE => upsample(src, dst, a.image, rows.clone(), code == SHUFFLE),
                _ => return Err(Error::Format),
            }
            out.write(self.io, rows, dst, resized(&mut scratch, dst.len())?)?;
        }
        Ok(())
    }
}

pub(super) fn run(
    io: &mut impl ModelIo,
    plan: Vec<Record>,
    input: super::Input,
    outputs: [u32; 10],
    native: bool,
) -> Result<(), Error> {
    let side = input.side;
    let maps = layout(
        Image {
            channels: 3,
            width: side,
            height: side,
        },
        &plan,
        &outputs,
    )?;
    store_input(io, &input, maps[0].disk)?;
    let start = (HEADER + plan.len() * size_of::<Record>()) as u64;
    let end = io.len(0)?;
    let mut weights = WeightReader {
        io,
        start,
        end,
        native,
        tile: Vec::new(),
    };
    for (index, op) in plan.into_iter().enumerate() {
        weights.disk_op(op, &maps, maps[index + 1].disk)?;
    }
    drop(weights);
    let mut heads = Vec::new();
    heads
        .try_reserve_exact(maps.len())
        .map_err(|_| Error::Memory)?;
    heads.resize_with(maps.len(), || None);
    for id in outputs {
        heads[id as usize] = Some(read_tensor(io, maps[id as usize].disk)?);
    }
    mask::write(
        io,
        &heads,
        &outputs[1..],
        super::tensor(&heads, outputs[0])?,
        side,
        &input.points,
    )
}
