//! Plan scratch offsets by last use and stream high-resolution graph activations in row bands.
use super::{
    ADD, CAT, CONV, Error, HALF, HEADER, Image, ModelIo, NEAREST, POOL, Record, SHUFFLE,
    TENSOR_LIMIT, Tensor, Vec, WeightReader, filled, operands, strips::Bank,
};
use core::{cmp::Reverse, ops::Range};
use nomi::conv::Conv2d;
use nomi_model_io::{FeatureValues, bands::RowFile};

mod cache;

pub(super) const ROWS: usize = 8;

#[derive(Clone, Copy)]
struct Slot {
    disk: RowFile,
    end: u64,
    last_use: usize,
    joined: Option<[u32; 2]>,
}

// A clipped first band can be a row smaller than the next one. Size both
// buffers before the first read so a later reallocation never needs space
// for the old and new bands while a cached output is being built.
struct Bands {
    input: usize,
    output: usize,
    staging: usize,
}

impl Bands {
    fn new(op: Record, maps: &[Slot], out: Image) -> Self {
        let [code, src, _, _, kernel, stride, ..] = op;
        let slot = maps[src as usize];
        let a = slot.disk.image;
        let rows = ROWS.min(out.height);
        let needed = match code {
            CONV => (rows - 1) * stride as usize + kernel as usize,
            POOL => rows + 4,
            SHUFFLE | NEAREST => rows.div_ceil(2),
            _ => rows,
        }
        .min(a.height);
        let input = needed * a.width * a.channels;
        let output = rows * out.width * out.channels;
        let read = if let Some([left, right]) = slot.joined {
            let channels = |id: u32| maps[id as usize].disk.image.channels;
            needed * a.width * channels(left).max(channels(right))
        } else {
            input
        };
        Self {
            input,
            output,
            staging: read.max(output),
        }
    }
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

// Like the host arena planner, try placing large live intervals first. Keep
// the chronological placement when it has the smaller high-water mark.
fn compact(maps: &mut [Slot]) -> Result<(), Error> {
    let mut order = filled(maps.len(), 0usize)?;
    let size = |i: usize| maps[i].end - maps[i].disk.base;
    // For equally large branches the later release is placed first, matching
    // the host compiler's tie-break. The graph has at most 513 slots. Inserting
    // their indices avoids linking a sorting network for the compound key.
    let key = |i: usize| (Reverse(size(i)), Reverse(maps[i].last_use));
    for i in 0..order.len() {
        let next = key(i);
        let at = order[..i].partition_point(|&j| key(j) <= next);
        order.copy_within(at..i, at + 1);
        order[at] = i;
    }
    let mut starts = filled(maps.len(), 0u64)?;
    let mut peak = 0;
    for (placed, &i) in order.iter().enumerate() {
        let bytes = size(i);
        if bytes == 0 {
            break;
        }
        let mut base = 0;
        while let Some(end) = order[..placed].iter().find_map(|&j| {
            let end = starts[j] + size(j);
            let overlapping_lives = i <= maps[j].last_use && j <= maps[i].last_use;
            (overlapping_lives && starts[j] < base + bytes && base < end).then_some(end)
        }) {
            base = end;
        }
        starts[i] = base;
        peak = peak.max(base + bytes);
    }
    if maps.iter().any(|slot| slot.end > peak) {
        for (slot, base) in maps.iter_mut().zip(starts) {
            slot.end = base + (slot.end - slot.disk.base);
            slot.disk.base = base;
        }
    }
    Ok(())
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
    // A convolution can read each channel group straight into its input band.
    // Keep both sources live until the convolution has read its final band.
    let mut joins = filled(last.len(), None)?;
    for (index, join) in plan.iter().enumerate() {
        let id = index + 1;
        if super::joined_conv(&plan[index..], id, last[id] == id + 1).is_some() {
            let parts = [join[1], join[2]];
            joins[id] = Some(parts);
            for src in parts {
                last[src as usize] = last[src as usize].max(id + 1);
            }
        }
    }
    let mut maps: Vec<Slot> = Vec::new();
    maps.try_reserve_exact(last.len())
        .map_err(|_| Error::Memory)?;
    let mut fused_until = if super::stem::eligible(plan, &last) {
        2
    } else {
        0
    };
    for (index, &last_use) in last.iter().enumerate() {
        let image = if index == 0 {
            input
        } else {
            shape(plan[index - 1], &maps)?
        };
        if index > fused_until {
            let op = plan[index - 1];
            let src = &mut maps[op[1] as usize];
            let private = last
                .get(index..index + 3)
                .is_some_and(|uses| uses.iter().enumerate().all(|(i, &at)| at == index + i + 1));
            if super::strips::chain(&plan[index - 1..], index, src.disk.image, 0, private).is_some()
            {
                fused_until = index + 3;
                // The final band is written while later input bands are still
                // being read. The full input and output ranges must coexist.
                src.last_use = src.last_use.max(fused_until);
            }
        }
        let bytes = if index < fused_until || joins[index].is_some() {
            0
        } else {
            image.elements().map_err(|_| Error::Shape)? as u64 * 4
        };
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
            joined: joins[index],
        });
    }
    compact(&mut maps)?;
    Ok(maps)
}

/// Visit the byte ranges reserved by the SD plan. The callback receives the
/// inclusive first/last operation and half-open file range. Fused intermediates
/// have an empty file range.
pub fn inspect_storage(
    io: &mut impl ModelIo,
    side: usize,
    mut visit: impl FnMut(usize, usize, Range<u64>),
) -> Result<(), Error> {
    if !super::valid_side(side) {
        return Err(Error::Shape);
    }
    let mut graph = super::graph(io)?;
    super::splits::fold(&mut graph.ops, &mut graph.outputs)?;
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

pub(super) fn resized<T: Default + Copy>(v: &mut Vec<T>, n: usize) -> Result<&mut [T], Error> {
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
        let slot = maps[a as usize];
        let a = slot.disk;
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
        let bands = Bands::new(op, maps, out.image);
        let mut result = FeatureValues::zeros(bands.output)?;
        let mut input = FeatureValues::zeros(bands.input)?;
        let mut scratch = FeatureValues::zeros(bands.staging)?;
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
            let src = &mut input[..needed.len() * a.image.width * a.image.channels];
            let dst = &mut result[..rows.len() * w * out.image.channels];
            if let Some([left, right]) = slot.joined {
                let x = maps[left as usize].disk;
                let y = maps[right as usize].disk;
                let (lo, hi) = src.split_at_mut(needed.len() * x.image.width * x.image.channels);
                x.read(self.io, needed.clone(), lo, &mut scratch)?;
                y.read(self.io, needed.clone(), hi, &mut scratch)?;
            } else {
                a.read(self.io, needed.clone(), src, &mut scratch)?;
            }
            match code {
                CONV => layer
                    .as_ref()
                    .ok_or(Error::Format)?
                    .run_band_with_scratch(src, rows.clone(), dst, &mut scratch, self.io.planes())
                    .map_err(|_| Error::Shape)?,
                ADD => {
                    maps[b as usize]
                        .disk
                        .read(self.io, rows.clone(), dst, &mut scratch)?;
                    for (out, &lhs) in dst.iter_mut().zip(src.iter()) {
                        let rhs = *out;
                        *out = lhs + rhs;
                    }
                }
                CAT => {
                    let (first, second) = dst.split_at_mut(src.len());
                    first.copy_from_slice(src);
                    maps[b as usize]
                        .disk
                        .read(self.io, rows.clone(), second, &mut scratch)?;
                }
                HALF => {
                    let at = arg as usize * dst.len();
                    dst.copy_from_slice(&src[at..][..dst.len()]);
                }
                POOL => pool(src, dst, needed, rows.clone(), a.image.width),
                NEAREST | SHUFFLE => upsample(src, dst, a.image, rows.clone(), code == SHUFFLE),
                _ => return Err(Error::Format),
            }
            out.write(self.io, rows, dst, &mut scratch)?;
        }
        Ok(())
    }
}

pub(super) fn run(
    io: &mut impl ModelIo,
    mut plan: Vec<Record>,
    input: super::Input,
    mut outputs: [u32; 10],
    native: bool,
) -> Result<super::Predictor, Error> {
    let side = input.side;
    let start = (HEADER + plan.len() * size_of::<Record>()) as u64;
    super::splits::fold(&mut plan, &mut outputs)?;
    let maps = layout(
        Image {
            channels: 3,
            width: side,
            height: side,
        },
        &plan,
        &outputs,
    )?;
    io.phase(c"image");
    let camera_stem = maps[0].end == 0;
    if !camera_stem {
        store_input(io, &input, maps[0].disk)?;
    }
    let end = io.len(0)?;
    let mut cache = cache::Cache::new(io);
    let mut weights = WeightReader {
        io: &mut cache,
        start,
        end,
        native,
        tile: Vec::new(),
    };
    let mut index = 0;
    if camera_stem {
        weights.io.phase(c"camera_stem");
        weights.camera_stem(&input, &plan, maps[2].disk)?;
        index = 2;
    }
    while index < plan.len() {
        let first = index + 1;
        weights.io.begin(first, &plan, &maps);
        let op = plan[index];
        let source = maps[op[1] as usize].disk;
        if maps[first].joined.is_some() {
            index += 1;
        } else if maps[first].end == maps[first].disk.base {
            let ops = plan[index..index + 4]
                .try_into()
                .map_err(|_| Error::Format)?;
            weights.io.phase(c"prototype_head");
            let out = maps[first + 3].disk;
            let mut input_staging = Vec::new();
            let mut output_staging = Vec::new();
            weights.shuffle_bands(
                source.image,
                ops,
                &mut |io, rows, band| {
                    source.read(io, rows, band, resized(&mut input_staging, band.len())?)
                },
                &mut |io, rows, band| {
                    out.write(io, rows, band, resized(&mut output_staging, band.len())?)
                },
            )?;
            index += 4;
        } else {
            weights.io.phase(super::op_phase(op));
            match weights.disk_op(op, &maps, maps[first].disk) {
                Err(Error::Memory) => {
                    weights.io.spill(first)?;
                    weights.disk_op(op, &maps, maps[first].disk)?;
                }
                result => result?,
            }
            index += 1;
        }
    }
    drop(weights);
    drop(cache);
    io.phase(c"read_heads");
    let mut heads = Vec::new();
    heads
        .try_reserve_exact(maps.len())
        .map_err(|_| Error::Memory)?;
    heads.resize_with(maps.len(), || None);
    for id in outputs {
        heads[id as usize] = Some(read_tensor(io, maps[id as usize].disk)?);
    }
    io.phase(c"proposals");
    super::Predictor::from_heads(heads, &outputs, side)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planned_strips_cover_clipped_edges_and_full_interior_windows() {
        for size in [4, 8, 9, 16, 17, 32, 33, 160] {
            let input = Image {
                channels: 64,
                width: size,
                height: size,
            };
            for kernel in [1, 3] {
                for stride in [1, 2] {
                    let op = [CONV, 0, 0, 128, kernel, stride, 0, 0];
                    let maps = layout(input, &[op], &[1; 10]).unwrap();
                    let out = maps[1].disk.image;
                    let plan = Bands::new(op, &maps, out);
                    let conv = Conv2d::new(
                        input,
                        128,
                        [kernel as usize; 2],
                        [stride as usize; 2],
                        [kernel as usize / 2; 2],
                        1,
                    )
                    .unwrap();
                    for y in (0..out.height).step_by(ROWS) {
                        let rows = y..(y + ROWS).min(out.height);
                        let needed = conv.input_rows(rows.clone()).unwrap();
                        assert!(plan.input >= needed.len() * input.width * input.channels);
                        assert!(plan.output >= rows.len() * out.width * out.channels);
                    }
                    assert_eq!(plan.staging, plan.input.max(plan.output));
                    if (size, kernel, stride) == (160, 3, 2) {
                        assert_eq!(plan.input * 4, 696_320);
                    }
                }
            }
        }
    }

    #[test]
    fn joined_convolution_reads_both_sources_through_its_last_band() {
        let image = Image {
            channels: 3,
            height: 32,
            width: 32,
        };
        let ops = [
            [CONV, 0, 0, 3, 1, 1, 0, 0],
            [CAT, 0, 1, 0, 0, 0, 0, 0],
            [CONV, 2, 0, 4, 3, 1, 0, 0],
        ];
        let slots = layout(image, &ops, &[3; 10]).unwrap();
        assert_eq!(slots[2].joined, Some([0, 1]));
        let plan = Bands::new(ops[2], &slots, slots[3].disk.image);
        assert_eq!(plan.input, 10 * 32 * 6);
        assert_eq!(plan.staging, ROWS * 32 * 4);
        assert_eq!(slots[2].disk.base, slots[2].end);
        assert!(slots[..2].iter().all(|s| s.last_use == 3));
        let mut outputs = [3; 10];
        outputs[1] = 2;
        let exported = layout(image, &ops, &outputs).unwrap();
        assert!(exported[2].joined.is_none());
        assert!(exported[2].end > exported[2].disk.base);
    }

    #[test]
    fn streamed_subpixel_head_keeps_source_until_final_store() {
        let input = Image {
            channels: 3,
            height: 32,
            width: 32,
        };
        let ops = [
            [CONV, 0, 0, 8, 1, 1, 0, 0],
            [SHUFFLE, 1, 0, 0, 0, 0, 0, 0],
            [CONV, 2, 0, 2, 3, 1, 0, 0],
            [CONV, 3, 0, 1, 1, 1, 0, 0],
        ];
        let slots = layout(input, &ops, &[4; 10]).unwrap();
        assert_eq!(slots[0].last_use, 4);
        assert!(slots[0].end <= slots[4].disk.base || slots[4].end <= slots[0].disk.base);
        assert!(slots[1..4].iter().all(|s| s.end == s.disk.base));
        let mut outputs = [4; 10];
        outputs[1] = 2;
        let shared = layout(input, &ops, &outputs).unwrap();
        assert!(shared.iter().all(|s| s.end > s.disk.base));
    }
}
