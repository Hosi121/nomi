//! Portable mixed-width integer kernels. Arena offsets and lengths are bytes.
use super::{BlockKernel, Depthwise16, Rounding, RowExecutor, RowWork, product};
use crate::{
    Error, Image,
    conv::Conv2d,
    graph::{Span, separate},
};
use serde::{Deserialize, Serialize};

/// A single output channel of a dense INT16 projection. The input span
/// ends at the last filter window, including when adjacent windows overlap.
pub struct Pointwise16<'a> {
    pub input: &'a [u8],
    pub input_stride: usize,
    pub filter: &'a [u8],
    pub bias: i64,
    pub shift: i8,
    pub rounding: Rounding,
    pub relu: bool,
    pub output_stride: usize,
}

/// Packed groups of eight INT16 filters, with an optional tail in the
/// output pitch. Each input position contains exactly `input_bytes` bytes.
pub struct PointwiseLayer16<'a> {
    pub input: &'a [u8],
    pub input_bytes: usize,
    pub weights: &'a [u8],
    pub biases: &'a [u8],
    pub shifts: &'a [u8],
    pub output_bytes: usize,
    pub relu: bool,
}

/// Eight filters sharing a sliding INT16 input window. Each run of
/// `row_bytes` has eight weights per input. INT8 filters stay compact.
/// Strides are in bytes, measured from the start of a run or pixel.
pub struct Projection16<'a> {
    pub input: &'a [u8],
    pub input_stride: usize,
    pub weights: &'a [u8],
    pub weight8: bool,
    pub rows: usize,
    pub row_bytes: usize,
    pub input_row_stride: usize,
    pub weight_row_stride: usize,
    pub biases: &'a [u8; 64],
    pub shifts: &'a [u8; 8],
    pub output_stride: usize,
    pub rounding: Rounding,
    pub relu: bool,
}

impl Projection16<'_> {
    /// Check the exact last load and store of a strided projection before
    /// passing any pointers to a vector backend.
    pub fn positions(&self, output_bytes: usize) -> Option<usize> {
        let last = self.rows.checked_sub(1)?;
        let weight_bytes = self
            .row_bytes
            .checked_mul(if self.weight8 { 4 } else { 8 })?;
        if self.row_bytes == 0
            || !self.row_bytes.is_multiple_of(2)
            || self.input_stride == 0
            || self.output_stride < 16
            || self.input_row_stride < self.row_bytes
            || self.weight_row_stride < weight_bytes
            || last
                .checked_mul(self.weight_row_stride)?
                .checked_add(weight_bytes)?
                != self.weights.len()
        {
            return None;
        }
        let window = last
            .checked_mul(self.input_row_stride)?
            .checked_add(self.row_bytes)?;
        let delta = self.input.len().checked_sub(window)?;
        let steps = delta / self.input_stride;
        (delta.is_multiple_of(self.input_stride)
            && steps.checked_mul(self.output_stride)?.checked_add(16)? == output_bytes)
            .then_some(steps + 1)
    }

    fn project(&self, backend: &impl BlockKernel, can_project: bool, out: &mut [u8]) {
        if can_project && backend.projection16(self, out) {
            return;
        }
        debug_assert!(self.positions(out.len()).is_some());
        let biases = core::array::from_fn::<_, 8, _>(|lane| {
            i64::from_le_bytes(self.biases[lane * 8..][..8].try_into().unwrap())
        });
        for (pixel, dest) in out.chunks_mut(self.output_stride).enumerate() {
            let mut sums = biases;
            for row in 0..self.rows {
                let x = &self.input[pixel * self.input_stride + row * self.input_row_stride..];
                let step = if self.weight8 { 8 } else { 16 };
                let w = &self.weights[row * self.weight_row_stride..][..self.row_bytes / 2 * step];
                for (i, weights) in w.chunks_exact(step).enumerate() {
                    let value = i64::from(sample(x, i));
                    for (lane, sum) in sums.iter_mut().enumerate() {
                        let weight = if self.weight8 {
                            i16::from(weights[lane] as i8)
                        } else {
                            sample(weights, lane)
                        };
                        *sum += value * i64::from(weight);
                    }
                }
            }
            for (lane, o) in dest[..16].chunks_exact_mut(2).enumerate() {
                let v = shifted(sums[lane], self.shifts[lane] as i8, self.rounding);
                o.copy_from_slice(&if self.relu { v.max(0) } else { v }.to_le_bytes());
            }
        }
    }
}

// Gather clipped RGB windows once for all output channels. A 3x3
// INT16 filter has 54 live bytes. Its zero tail allows four aligned loads.
#[inline(never)]
fn rgb_windows(
    spec: Conv2d,
    input: &[u8],
    first: usize,
    out: &mut [u8],
    mut project: impl FnMut(&[u8], &mut [u8]) -> bool,
) -> bool {
    const WIDTH: usize = 64;
    // The P4 reuses each filter setup for 16 windows (1 KiB of
    // scratch). Keep the smaller 512-byte tile on the S3.
    const BATCH: usize = if cfg!(target_arch = "riscv32") { 16 } else { 8 };
    let mut tile = super::Aligned([0u8; WIDTH * BATCH]);
    let i = spec.input();
    let o = spec.output();
    let [py, px] = spec.padding;
    let [sy, sx] = spec.stride;
    for (batch, part) in out.chunks_mut(BATCH * o.channels * 2).enumerate() {
        let n = part.len() / (o.channels * 2);
        let packed = &mut tile.0[..n * WIDTH];
        for (j, patch) in packed.chunks_exact_mut(WIDTH).enumerate() {
            let pixel = first + batch * BATCH + j;
            let y = pixel / o.width * sy;
            let x = pixel % o.width * sx;
            let start = x.saturating_sub(px);
            if x >= px && start + 3 <= i.width && y >= py && y - py + 3 <= i.height {
                // A complete INT16 RGB row always has 18 bytes. The last
                // ten bytes of the aligned patch stay zero across batches.
                let pitch = i.width * 6;
                let src = ((y - py) * i.width + start) * 6;
                let window = &input[src..][..2 * pitch + 18];
                patch[..18].copy_from_slice(&window[..18]);
                patch[18..36].copy_from_slice(&window[pitch..][..18]);
                patch[36..54].copy_from_slice(&window[2 * pitch..]);
                continue;
            }
            let skip = px.saturating_sub(x).min(3);
            let bytes = 6 * (3 - skip).min(i.width.saturating_sub(start));
            patch[..54].fill(0);
            if bytes > 0 {
                for ky in 0..3 {
                    let row = (y + ky).wrapping_sub(py);
                    if row < i.height {
                        let src = (row * i.width + start) * 6;
                        let dst = (ky * 3 + skip) * 6;
                        patch[dst..dst + bytes].copy_from_slice(&input[src..src + bytes]);
                    }
                }
            }
        }
        if !project(packed, part) {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Operand {
    Tensor(Span),
    Constant(Span),
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum WideOp {
    Requant {
        src: Span,
        dst: Span,
        input16: bool,
        output16: bool,
        shift: i8,
    },
    Lookup {
        src: Span,
        dst: Span,
        table: Span,
    },
    Conv {
        src: Span,
        dst: Span,
        filter: Span,
        bias: Span,
        shifts: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        pad: [u32; 2],
        groups: u32,
        relu: bool,
        weight8: bool,
        activation8: bool,
        dilation: u32,
    },
    Binary {
        left: Span,
        right: Operand,
        dst: Span,
        kind: Binary,
        factor: f32,
    },
    Average {
        src: Span,
        dst: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        factor: f32,
    },
    /// Dense INT16 1×1 or temporal 1×K convolution. Weights are tap-major
    /// inside each full block of eight output channels. Pointwise layers
    /// may end with individual contiguous filters, without padding.
    PackedConv {
        src: Span,
        dst: Span,
        filter: Span,
        bias: Span,
        shifts: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        relu: bool,
    },
    /// Dense INT16 3×3, one pixel of zero padding and stride 1 or 2.
    /// Keep the export's eight output lanes adjacent for each filter tap.
    /// RGB input windows use five zero samples after the 27 live taps.
    PackedConv3x3 {
        src: Span,
        dst: Span,
        filter: Span,
        bias: Span,
        shifts: Span,
        hwc: [u32; 3],
        stride: u32,
        relu: bool,
    },
    /// Eight tap-major INT8 filters per block, INT16 inputs and outputs.
    /// A final incomplete pointwise block is channel-major as in PackedConv.
    PackedConvW8 {
        src: Span,
        dst: Span,
        filter: Span,
        bias: Span,
        shifts: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        relu: bool,
    },
    /// A frame-axis cache works on bytes for both INT8 and INT16. The
    /// output lives for the entire plan, including between invocations.
    StreamingCache {
        src: Span,
        dst: Span,
    },
    /// Interleave a common channel interval of two NHWC byte tensors.
    /// One output pixel has `2 * pairs` channels in left, right order.
    Interleave {
        left: Span,
        right: Span,
        dst: Span,
        stride: u32,
        start: u32,
        pairs: u32,
    },
    /// Reduce an INT8 sequence to one INT16 code per channel. An optional
    /// center and product shift preserve the quantized variance stages.
    FrameMean {
        src: Span,
        dst: Span,
        widen: u8,
        square: Option<(Span, u8)>,
        factor: f32,
    },
}

#[inline]
fn sample(data: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([data[2 * i], data[2 * i + 1]])
}
pub(super) fn shifted(value: i64, shift: i8, round: Rounding) -> i16 {
    if shift <= 0 {
        return ((value.clamp(-32768, 32767) as i32) << (-i16::from(shift)).min(16))
            .clamp(-32768, 32767) as i16;
    }
    let bits = shift as u32;
    if bits > 63 {
        return 0;
    }
    let floor = value >> bits;
    if round == Rounding::HalfUp {
        return (floor + ((value >> (bits - 1)) & 1)).clamp(-32768, 32767) as i16;
    }
    let half = 1u64 << (bits - 1);
    let rem = value as u64 & ((1u64 << bits) - 1);
    (floor + i64::from(rem > half || (rem == half && floor & 1 != 0))).clamp(-32768, 32767) as i16
}
#[inline]
fn rescale(v: i16, shift: i8, round: Rounding) -> i16 {
    let v = i32::from(v);
    if shift <= 0 {
        return (v << (-i16::from(shift)).min(16)).clamp(-32768, 32767) as i16;
    }
    if shift >= 16 {
        return 0;
    }
    let half = 1 << (shift - 1);
    let correction = i32::from(round == Rounding::HalfEven && (v >> shift) & 1 == 0);
    ((v + half - correction) >> shift) as i16
}

#[inline]
pub(super) fn round_f32(value: f32, round: Rounding) -> i16 {
    match round {
        Rounding::HalfUp => libm::floorf(value + 0.5) as i16,
        Rounding::HalfEven => crate::quant::nearest_i32(value).clamp(-32768, 32767) as i16,
    }
}

// P4 multiplies complete vectors as integers, even when a channel
// vector is reused across pixels. Converting
// the product to f32 before scaling can introduce a second rounding:
// 8194² / 65536 is just above 1024.5, but f32 turns it into an exact tie.
pub(super) fn product_shift(factor: f32) -> Option<u8> {
    let bits = factor.to_bits();
    let exponent = bits >> 23;
    if bits & 0x807f_ffff == 0 && (96..127).contains(&exponent) {
        Some((127 - exponent) as u8)
    } else {
        None
    }
}

/// Check the entire signed INT16 bank once, before splitting it into
/// overlapping rows. Even the partial sums of a clipped window must fit
/// a signed 40-bit accumulator. Reserve half an ulp for shifts up to 31.
pub fn fits_40bit_projection(weights: &[u8], biases: &[u8]) -> bool {
    if biases.is_empty()
        || !biases.len().is_multiple_of(64)
        || weights.is_empty()
        || !weights.len().is_multiple_of(biases.len() / 4)
    {
        return false;
    }
    let taps = weights.len() / (biases.len() / 4);
    let bias = biases
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()).unsigned_abs())
        .max()
        .unwrap();
    let Some(room) = ((1u64 << 39) - 1 - (1 << 30)).checked_sub(bias) else {
        return false;
    };
    // Each input factor has magnitude at most 2^15. Small filters meet
    // the bound even at both signed extremes, without reading the bank.
    let limit = (room >> 15) as u32;
    if taps <= (limit >> 15) as usize {
        return true;
    }
    for block in weights.chunks_exact(taps * 16) {
        let mut mass = [0u32; 8];
        for row in block.chunks_exact(16) {
            for (lane, w) in mass.iter_mut().zip(row.chunks_exact(2)) {
                let value = i16::from_le_bytes([w[0], w[1]]);
                *lane = lane.saturating_add(u32::from(value.unsigned_abs()));
            }
        }
        if mass.iter().any(|&v| v > limit) {
            return false;
        }
    }
    true
}

fn check_bias_bound(biases: &[u8], taps: usize, magnitude: i64) -> Result<(), Error> {
    let radius = i64::try_from(taps)
        .ok()
        .and_then(|n| n.checked_mul(magnitude))
        .ok_or(Error::SizeOverflow)?;
    // Equal top bits imply a signed 63-bit bias. Every prefix can then
    // add or subtract up to 2^62 without leaving the signed 64-bit range.
    // Inspect just the last byte of each little-endian coefficient first.
    if radius <= 1 << 62
        && biases
            .chunks_exact(8)
            .all(|b| (-64..64).contains(&(b[7] as i8)))
    {
        return Ok(());
    }
    for raw in biases.chunks_exact(8) {
        let bias = i64::from_le_bytes(raw.try_into().unwrap());
        if bias.checked_sub(radius).is_none() || bias.checked_add(radius).is_none() {
            return Err(Error::InvalidQuantization);
        }
    }
    Ok(())
}

impl WideOp {
    pub(super) fn execute<K: BlockKernel>(
        self,
        data: &[u8],
        round: Rounding,
        arena: &mut [i8],
        backend: &K,
        executor: &impl RowExecutor<K>,
        saved: Option<&[i8]>,
    ) -> Result<(), Error> {
        if let Self::Binary {
            left,
            right: Operand::Constant(bias),
            kind: Binary::Add,
            dst,
            factor,
        } = self
            && left == dst
            && factor.is_finite()
        {
            return super::bias_in_place(
                arena.get_mut(dst.range()?).ok_or(Error::Length)?,
                super::as_i8(bias.read(data)?),
                true,
                backend,
                executor,
            );
        }
        let arena = bytemuck::cast_slice_mut::<i8, u8>(arena);
        match self {
            Self::Interleave {
                left,
                right,
                dst,
                stride,
                start,
                pairs,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let (a, b) = (sources.get(left)?, sources.get(right)?);
                let [stride, start, pairs] = [stride, start, pairs].map(|n| n as usize);
                let width = product(&[2, pairs])?;
                if start.checked_add(pairs).is_none_or(|end| end > stride)
                    || !out.len().is_multiple_of(width)
                    || a.len() != product(&[out.len() / width, stride])?
                    || b.len() != a.len()
                {
                    return Err(Error::Length);
                }
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(width, 1),
                    |kernel, first, out| {
                        let range = first * stride..(first + out.len() / width) * stride;
                        let (a, b) = (&a[range.clone()], &b[range]);
                        if kernel.interleave(a, b, out, [stride, start, pairs]) {
                            return Ok(());
                        }
                        let mut offset = start;
                        for pixel in out.chunks_exact_mut(width) {
                            let x = &a[offset..offset + pairs];
                            let y = &b[offset..offset + pairs];
                            for ((pair, &l), &r) in pixel.chunks_exact_mut(2).zip(x).zip(y) {
                                pair.copy_from_slice(&[l as i8, r as i8]);
                            }
                            offset += stride;
                        }
                        Ok(())
                    },
                )?;
            }
            Self::StreamingCache { src, dst } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                if input.is_empty() || input.len() > out.len() {
                    return Err(Error::Length);
                }
                // The last history bytes of [old history, previous input]
                // are exactly the prefix for the next invocation, even
                // when a chunk is smaller than the history window.
                let history = out.len() - input.len();
                out.copy_within(input.len().., 0);
                out[history..].copy_from_slice(input);
            }
            Self::Requant {
                src,
                dst,
                input16,
                output16,
                shift,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                let iw = 1 + usize::from(input16);
                let ow = 1 + usize::from(output16);
                if !input.len().is_multiple_of(iw)
                    || !out.len().is_multiple_of(ow)
                    || input.len() / iw != out.len() / ow
                {
                    return Err(Error::Length);
                }
                // A signed 16-bit sample and its rounding increment fit i32.
                // Group work by sample so odd split points never cut a word.
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(ow, 1),
                    |backend, first, out| {
                        let input = &input[first * iw..][..out.len() / ow * iw];
                        if backend.requantize_band(input, out, [iw, ow], shift, round) {
                            return Ok(());
                        }
                        if !input16 && output16 && (-8..=0).contains(&shift) {
                            // Widening an i8 by at most eight bits never clips.
                            for (&x, o) in input.iter().zip(out.chunks_exact_mut(2)) {
                                let value = i16::from(x as i8) << -shift;
                                o.copy_from_slice(bytemuck::cast_slice(&value.to_le_bytes()));
                            }
                            return Ok(());
                        }
                        for (i, o) in out.chunks_exact_mut(ow).enumerate() {
                            let v = if input16 {
                                sample(input, i)
                            } else {
                                i16::from(input[i] as i8)
                            };
                            let v = rescale(v, shift, round);
                            if output16 {
                                o.copy_from_slice(bytemuck::cast_slice(&v.to_le_bytes()));
                            } else {
                                o[0] = v.clamp(-128, 127) as i8;
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::Lookup { src, dst, table } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                let region = table;
                let table = region.read(data)?;
                let intervals = (table.len() / 2).checked_sub(1).ok_or(Error::Length)?;
                if !intervals.is_power_of_two()
                    || intervals > 65536
                    || !table.len().is_multiple_of(2)
                    || input.len() != out.len()
                    || !out.len().is_multiple_of(2)
                {
                    return Err(Error::Length);
                }
                let bits = 16 - intervals.trailing_zeros();
                let half = (1usize << bits) / 2;
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(2, 1),
                    |backend, first, out| {
                        let index = |word: u16| {
                            let v = usize::from(word ^ 0x8000);
                            let whole = v >> bits;
                            // Ties round upward unless the lower neighbor is even.
                            let correction = usize::from(
                                bits != 0 && round == Rounding::HalfEven && whole & 1 == 0,
                            );
                            (v + half - correction) >> bits
                        };
                        let input = &input[first * 2..][..out.len()];
                        if backend.lookup16(data, region, input, out, round) {
                            return Ok(());
                        }
                        if let (Ok(words), Ok(values), Ok(dst)) = (
                            bytemuck::try_cast_slice::<_, u16>(input),
                            bytemuck::try_cast_slice::<_, u16>(table),
                            bytemuck::try_cast_slice_mut::<_, u16>(out),
                        ) {
                            // The common 2048-interval table uses five low bits
                            // for rounding. Keep the extra upper endpoint live.
                            if let Ok(table) = <&[u16; 2049]>::try_from(values) {
                                if round == Rounding::HalfUp {
                                    for (&word, o) in words.iter().zip(dst) {
                                        let v = usize::from(u16::from_le(word) ^ 0x8000);
                                        *o = table[(v + 16) >> 5];
                                    }
                                } else {
                                    for (&word, o) in words.iter().zip(dst) {
                                        let v = usize::from(u16::from_le(word) ^ 0x8000);
                                        *o = table[(v + 15 + ((v >> 5) & 1)) >> 5];
                                    }
                                }
                            } else {
                                for (&word, o) in words.iter().zip(dst) {
                                    *o = values[index(u16::from_le(word))];
                                }
                            }
                        } else {
                            for (i, o) in out.chunks_exact_mut(2).enumerate() {
                                let ix = index(sample(input, i) as u16);
                                o.copy_from_slice(bytemuck::cast_slice(&table[ix * 2..][..2]));
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::Binary {
                left,
                right,
                dst,
                kind,
                factor,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let a = sources.get(left)?;
                let b = match right {
                    Operand::Tensor(s) => sources.get(s)?,
                    Operand::Constant(s) => s.read(data)?,
                };
                if b.is_empty()
                    || !b.len().is_multiple_of(2)
                    || !a.len().is_multiple_of(b.len())
                    || a.len() != out.len()
                    || !factor.is_finite()
                {
                    return Err(Error::Length);
                }
                // For a positive power-of-two multiplier, the INT16
                // product has at most 16 significant bits. Its conversion
                // to FP32 is exact, so one rounded shift suffices.
                let scalar_shift = if b.len() == 2
                    && matches!(kind, Binary::Mul)
                    && round == Rounding::HalfEven
                    && let Ok(y) = u16::try_from(sample(b, 0))
                    && y.is_power_of_two()
                {
                    product_shift(f32::from(y) * factor)
                } else {
                    None
                };
                let mul_shift = if matches!(kind, Binary::Mul)
                    && round == Rounding::HalfEven
                    && b.len().is_multiple_of(16)
                {
                    product_shift(factor)
                } else {
                    None
                };
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(2, 1),
                    |backend, first, out| {
                        if let Some(s) = scalar_shift {
                            let input = &a[first * 2..][..out.len()];
                            if !backend.requantize_band(input, out, [2, 2], s as i8, round) {
                                for (v, o) in input.chunks_exact(2).zip(out.chunks_exact_mut(2)) {
                                    let x = rescale(sample(v, 0), s as i8, round);
                                    o.copy_from_slice(bytemuck::cast_slice(&x.to_le_bytes()));
                                }
                            }
                            return Ok(());
                        }
                        // Split at broadcast boundaries. A worker can start
                        // partway through the right-hand operand.
                        let mut out = bytemuck::cast_slice_mut::<i8, u8>(out);
                        let mut left = &a[first * 2..];
                        let mut right = &b[first * 2 % b.len()..];
                        while !out.is_empty() {
                            let n = out.len().min(right.len());
                            let (dest, rest) = out.split_at_mut(n);
                            let done = if let Some(shift) = mul_shift
                                && backend.mul16(&left[..n], &right[..n], dest, shift)
                            {
                                n
                            } else if matches!(kind, Binary::Add | Binary::Sub) {
                                backend.add_sub16(
                                    &left[..n],
                                    &right[..n],
                                    dest,
                                    matches!(kind, Binary::Sub),
                                )
                            } else {
                                0
                            };
                            for ((l, r), o) in left[done..n]
                                .chunks_exact(2)
                                .zip(right[done..n].chunks_exact(2))
                                .zip(dest[done..].chunks_exact_mut(2))
                            {
                                let x = sample(l, 0);
                                let y = sample(r, 0);
                                let v = match kind {
                                    Binary::Add => x.saturating_add(y),
                                    Binary::Sub => x.saturating_sub(y),
                                    Binary::Mul => {
                                        let p = i32::from(x) * i32::from(y);
                                        if let Some(s) = mul_shift {
                                            shifted(i64::from(p), s as i8, round)
                                        } else {
                                            round_f32(p as f32 * factor, round)
                                        }
                                    }
                                    Binary::Div => {
                                        round_f32(f32::from(x) * (factor / f32::from(y)), round)
                                    }
                                };
                                o.copy_from_slice(&v.to_le_bytes());
                            }
                            left = &left[n..];
                            right = b;
                            out = rest;
                        }
                        Ok(())
                    },
                )?;
            }
            Self::FrameMean {
                src,
                dst,
                widen,
                square,
                factor,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let input = super::as_i8(sources.get(src)?);
                let channels = out.len() / 2;
                if widen > 8
                    || !factor.is_finite()
                    || channels == 0
                    || !out.len().is_multiple_of(2)
                    || input.is_empty()
                    || !input.len().is_multiple_of(channels)
                {
                    return Err(Error::InvalidShape);
                }
                let squared = if let Some((center, shift)) = square {
                    let center = sources.get(center)?;
                    if center.len() != out.len()
                        || !(1..=31).contains(&shift)
                        || round != Rounding::HalfEven
                    {
                        return Err(Error::InvalidModel);
                    }
                    Some((center, shift))
                } else {
                    None
                };
                let frames = input.len() / channels;
                let lanes = if channels.is_multiple_of(16) { 16 } else { 1 };
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(lanes * 2, frames),
                    |backend, first, out| {
                        for (block, values) in out.chunks_exact_mut(2 * lanes).enumerate() {
                            let at = (first + block) * lanes;
                            let rows = &input[at..][..(frames - 1) * channels + lanes];
                            let mut sums = super::Aligned([0i32; 16]);
                            let fast = lanes == 16
                                && if let Some((center, shift)) = squared {
                                    widen == 8
                                        && frames <= i32::MAX as usize / 32767
                                        && backend.sum_centered_squares(
                                            rows,
                                            channels,
                                            &center[2 * at..][..32],
                                            shift,
                                            &mut sums.0,
                                        )
                                } else {
                                    frames <= 1 << 24
                                        && backend.sum_channels(rows, channels, &mut sums.0)
                                };
                            for (i, dst) in values.chunks_exact_mut(2).enumerate() {
                                let sum = if fast {
                                    i64::from(sums.0[i])
                                        << if squared.is_none() { widen } else { 0 }
                                } else {
                                    let mut sum = 0i64;
                                    for &code in rows[i..].iter().step_by(channels) {
                                        let x = i16::from(code) << widen;
                                        let term = if let Some((center, shift)) = squared {
                                            let delta =
                                                i64::from(x.saturating_sub(sample(center, at + i)));
                                            shifted(delta * delta, shift as i8, round)
                                        } else {
                                            x
                                        };
                                        sum += i64::from(term);
                                    }
                                    sum
                                };
                                let v =
                                    round_f32(crate::quant::accumulator_f32(sum) * factor, round);
                                dst.copy_from_slice(bytemuck::cast_slice(&v.to_le_bytes()));
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::Average {
                src,
                dst,
                hwc,
                kernel,
                stride,
                factor,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let [kh, kw] = kernel.map(|v| v as usize);
                let [sy, sx] = stride.map(|v| v as usize);
                if kh == 0
                    || kw == 0
                    || sy == 0
                    || sx == 0
                    || kh > h
                    || kw > w
                    || !factor.is_finite()
                    || product(&[h, w, c, 2])? != input.len()
                {
                    return Err(Error::InvalidShape);
                }
                let ow = (w - kw) / sx + 1;
                let oh = (h - kh) / sy + 1;
                if product(&[oh, ow, c, 2])? != out.len() {
                    return Err(Error::Length);
                }
                // A single output pixel can reduce hundreds of frames.
                // Split its channels, keeping each reduction in one task.
                let thirds = [kh, kw] == [3, 2] && factor == 1. / 3.;
                let lanes = if thirds && ow * oh > 1 {
                    c
                } else if c.is_multiple_of(8) {
                    8
                } else {
                    1
                };
                let area = kh * kw;
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(2 * lanes, area),
                    |backend, start, out| {
                        if thirds && lanes == c && sx == 2 {
                            let strip = super::AverageStrip {
                                input: bytemuck::cast_slice(input),
                                pitch: 2 * w * c,
                                pixel: 2 * c,
                                kind: super::AveragePair::Third16,
                                rounding: round,
                            };
                            if strip.reduce(backend, start, ow, sy, out) {
                                return Ok(());
                            }
                        }
                        for (block, dst) in out.chunks_exact_mut(2 * lanes).enumerate() {
                            let i = (start + block) * lanes;
                            let pos = i / c;
                            let first = ((pos / ow * sy) * w + pos % ow * sx) * c + i % c;
                            if thirds {
                                super::pool_thirds(
                                    &input.as_chunks::<2>().0[first..],
                                    w * c,
                                    c,
                                    bytemuck::cast_slice_mut(dst),
                                    |v| i32::from(i16::from_le_bytes(v)),
                                    |v| (v.clamp(-32768, 32767) as i16).to_le_bytes(),
                                );
                                continue;
                            }
                            let mut sums = super::Aligned([0i64; 8]);
                            let contiguous = kh == 1 || kw == w;
                            let vectorized = lanes == 8
                                && contiguous
                                && backend.sum_channels16(
                                    &input[2 * first..][..2 * ((area - 1) * c + 8)],
                                    c * 2,
                                    &mut sums.0,
                                );
                            if !vectorized {
                                for y in 0..kh {
                                    for x in 0..kw {
                                        let from = first + (y * w + x) * c;
                                        for (ch, sum) in sums.0[..lanes].iter_mut().enumerate() {
                                            *sum += i64::from(sample(input, from + ch));
                                        }
                                    }
                                }
                            }
                            for (o, &sum) in dst.chunks_exact_mut(2).zip(&sums.0) {
                                let v =
                                    round_f32(crate::quant::accumulator_f32(sum) * factor, round);
                                o.copy_from_slice(bytemuck::cast_slice(&v.to_le_bytes()));
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::PackedConv {
                src,
                dst,
                filter,
                bias,
                shifts,
                hwc,
                kernel,
                relu,
            }
            | Self::PackedConvW8 {
                src,
                dst,
                filter,
                bias,
                shifts,
                hwc,
                kernel,
                relu,
            } => {
                let weight8 = matches!(self, Self::PackedConvW8 { .. });
                let ww = if weight8 { 1 } else { 2 };
                let (sources, out) = separate(arena, dst)?;
                let input = match saved {
                    Some(x) => bytemuck::cast_slice(x),
                    None => sources.get(src)?,
                };
                let weights = filter.read(data)?;
                let biases = bias.read(data)?;
                let scales = shifts.read(data)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let [kh, kw] = kernel.map(|v| v as usize);
                let oc = scales.len();
                if kh != 1
                    || kw == 0
                    || kw > w
                    || (kw != 1 && h != 1)
                    || !c.is_multiple_of(4 * ww)
                    || oc < 8
                    || !oc.is_multiple_of(if kw == 1 { 2 } else { 8 })
                {
                    return Err(Error::InvalidShape);
                }
                let positions = product(&[h, w - kw + 1])?;
                let taps = product(&[c, kw])?;
                if product(&[h, w, c, 2])? != input.len()
                    || product(&[taps, oc, ww])? != weights.len()
                    || product(&[oc, 8])? != biases.len()
                    || product(&[positions, oc, 2])? != out.len()
                {
                    return Err(Error::Length);
                }
                check_bias_bound(biases, taps, if weight8 { 1 << 22 } else { 1 << 30 })?;
                let can_project = round == Rounding::HalfEven
                    || (!weight8 && fits_40bit_projection(weights, biases));
                // A single-vector fully connected layer has no positions to
                // divide. Split it across complete output blocks instead.
                let split_channels = positions == 1 && oc.is_multiple_of(8);
                let row = if split_channels { 16 } else { oc * 2 };
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(row, taps / 2),
                    |backend, first, band| {
                        let band = bytemuck::cast_slice_mut::<i8, u8>(band);
                        let (x, base, count) = if split_channels {
                            (0, first * 8, band.len() / 2)
                        } else {
                            (first, 0, oc)
                        };
                        let n = band.len() / (count * 2);
                        let input = &input[x * c * 2..][..((n - 1) * c + taps) * 2];
                        let full = count / 8 * 8;
                        let bulk = round == Rounding::HalfEven
                            && kw == 1
                            && !weight8
                            && full >= 16
                            && backend.pointwise_layer16(
                                &PointwiseLayer16 {
                                    input,
                                    input_bytes: c * 2,
                                    weights: &weights[base * c * 2..][..full * c * 2],
                                    biases: &biases[base * 8..][..full * 8],
                                    shifts: &scales[base..][..full],
                                    output_bytes: count * 2,
                                    relu,
                                },
                                band,
                            );
                        let start = if bulk { full } else { 0 };
                        for offset in (start..full).step_by(8) {
                            let ch = base + offset;
                            let block = Projection16 {
                                input,
                                input_stride: c * 2,
                                weights: &weights[ch * taps * ww..][..taps * 8 * ww],
                                weight8,
                                rows: 1,
                                row_bytes: taps * 2,
                                input_row_stride: taps * 2,
                                weight_row_stride: taps * 8 * ww,
                                biases: biases[ch * 8..][..64].try_into().unwrap(),
                                shifts: scales[ch..][..8].try_into().unwrap(),
                                output_stride: count * 2,
                                rounding: round,
                                relu,
                            };
                            let dst = &mut band[offset * 2..][..(n - 1) * count * 2 + 16];
                            block.project(backend, can_project, dst);
                        }
                        // The export places each leftover filter in one
                        // contiguous row. Avoid a padded load or store at
                        // either end of these tightly packed tensors.
                        for ch in full..count {
                            let w = &weights[ch * taps * ww..][..taps * ww];
                            let bias =
                                i64::from_le_bytes(biases[ch * 8..][..8].try_into().unwrap());
                            for (x, dst) in input
                                .chunks_exact(taps * 2)
                                .zip(band.chunks_exact_mut(count * 2))
                            {
                                let dot = backend.wide_dot(x, w, [2, ww]).unwrap_or_else(|| {
                                    (0..taps)
                                        .map(|i| {
                                            let k = if weight8 {
                                                i16::from(w[i] as i8)
                                            } else {
                                                sample(w, i)
                                            };
                                            i64::from(sample(x, i)) * i64::from(k)
                                        })
                                        .sum()
                                });
                                let y = shifted(bias + dot, scales[ch] as i8, round);
                                dst[ch * 2..][..2].copy_from_slice(
                                    &if relu { y.max(0) } else { y }.to_le_bytes(),
                                );
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::PackedConv3x3 {
                src,
                dst,
                filter,
                bias,
                shifts,
                hwc,
                stride,
                relu,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                let weights = filter.read(data)?;
                let biases = bias.read(data)?;
                let scales = shifts.read(data)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let oc = scales.len();
                let step = stride as usize;
                if !matches!(step, 1 | 2)
                    || (c != 3 && !c.is_multiple_of(8))
                    || !oc.is_multiple_of(8)
                {
                    return Err(Error::InvalidShape);
                }
                let (oh, ow) = (h.div_ceil(step), w.div_ceil(step));
                let taps = if c == 3 { 32 } else { product(&[9, c])? };
                if product(&[h, w, c, 2])? != input.len()
                    || product(&[taps, oc, 2])? != weights.len()
                    || product(&[oc, 8])? != biases.len()
                    || product(&[oh, ow, oc, 2])? != out.len()
                {
                    return Err(Error::Length);
                }
                check_bias_bound(biases, taps, 1 << 30)?;
                let can_project =
                    round == Rounding::HalfEven || fits_40bit_projection(weights, biases);
                let row = ow * oc * 2;
                if c == 3 {
                    let spec = Conv2d::new(
                        Image {
                            height: h,
                            width: w,
                            channels: c,
                        },
                        oc,
                        [3, 3],
                        [step; 2],
                        [1, 1],
                        1,
                    )?;
                    executor.run(
                        backend,
                        bytemuck::cast_slice_mut(out),
                        RowWork::new(oc * 2, taps / 2),
                        |backend, first, band| {
                            let band = bytemuck::cast_slice_mut::<i8, u8>(band);
                            rgb_windows(spec, input, first, band, |tile, dst| {
                                let end = dst.len() - oc * 2 + 16;
                                for ch in (0..oc).step_by(8) {
                                    let block = Projection16 {
                                        input: tile,
                                        input_stride: 64,
                                        weights: &weights[ch * 64..][..512],
                                        weight8: false,
                                        rows: 1,
                                        row_bytes: 64,
                                        input_row_stride: 64,
                                        weight_row_stride: 512,
                                        biases: biases[ch * 8..][..64].try_into().unwrap(),
                                        shifts: scales[ch..][..8].try_into().unwrap(),
                                        output_stride: oc * 2,
                                        rounding: round,
                                        relu,
                                    };
                                    block.project(backend, can_project, &mut dst[ch * 2..][..end]);
                                }
                                true
                            });
                            Ok(())
                        },
                    )?;
                    return Ok(());
                }
                // Only a window centred on the final column loses a tap on
                // the right. For width 1 the left window covers both edges.
                let right = ow - usize::from(ow > 1 && (ow - 1) * step == w - 1);
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(row, taps / 2),
                    |backend, first, band| {
                        let band = bytemuck::cast_slice_mut::<i8, u8>(band);
                        for (dy, line) in band.chunks_exact_mut(row).enumerate() {
                            let y = (first + dy) * step;
                            let iy = y.saturating_sub(1);
                            let ky = usize::from(y == 0);
                            let rows = (3 - ky).min(h - iy);
                            for (x, end) in [(0, 1), (1, right), (right, ow)] {
                                if x == end {
                                    continue;
                                }
                                let ix = (x * step).saturating_sub(1);
                                let kx = usize::from(x == 0);
                                let width = (3 - kx).min(w - ix);
                                let steps = end - x - 1;
                                let start = (iy * w + ix) * c * 2;
                                let len = ((rows - 1) * w + steps * step + width) * c * 2;
                                let input = &input[start..][..len];
                                let offset = (ky * 3 + kx) * c * 16;
                                let count = ((rows - 1) * 3 + width) * c * 16;
                                for ch in (0..oc).step_by(8) {
                                    let block = Projection16 {
                                        input,
                                        input_stride: step * c * 2,
                                        weights: &weights[ch * taps * 2 + offset..][..count],
                                        weight8: false,
                                        rows,
                                        row_bytes: width * c * 2,
                                        input_row_stride: w * c * 2,
                                        weight_row_stride: 3 * c * 16,
                                        biases: biases[ch * 8..][..64].try_into().unwrap(),
                                        shifts: scales[ch..][..8].try_into().unwrap(),
                                        output_stride: oc * 2,
                                        rounding: round,
                                        relu,
                                    };
                                    let dst = &mut line[(x * oc + ch) * 2..][..steps * oc * 2 + 16];
                                    block.project(backend, can_project, dst);
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::Conv {
                src,
                dst,
                filter,
                bias,
                shifts,
                hwc,
                kernel,
                stride,
                pad,
                groups,
                relu,
                weight8,
                activation8,
                dilation,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                let weights = filter.read(data)?;
                let biases = bias.read(data)?;
                let shifts = shifts.read(data)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let groups = groups as usize;
                let oc = shifts.len();
                let kernel = kernel.map(|v| v as usize);
                let stride = stride.map(|v| v as usize);
                let pad = pad.map(|v| v as usize);
                let dilation = dilation as usize;
                if dilation == 0 || kernel.contains(&0) {
                    return Err(Error::InvalidShape);
                }
                let kw = (kernel[1] - 1)
                    .checked_mul(dilation)
                    .and_then(|v| v.checked_add(1))
                    .ok_or(Error::SizeOverflow)?;
                let aw = if activation8 { 1 } else { 2 };
                let spec = Conv2d::new(
                    Image {
                        height: h,
                        width: w,
                        channels: c,
                    },
                    oc,
                    [kernel[0], kw],
                    stride,
                    pad,
                    groups,
                )?;
                let ww = if weight8 { 1 } else { 2 };
                let taps = product(&[kernel[0], kernel[1], c / groups])?;
                if product(&[oc, taps, ww])? != weights.len()
                    || product(&[oc, 8])? != biases.len()
                    || product(&[h, w, c, aw])? != input.len()
                    || product(&[spec.output().elements()?, aw])? != out.len()
                {
                    return Err(Error::Length);
                }
                let ic = c / groups;

                // Validate the accumulator bound once per filter, including untrusted packs.
                check_bias_bound(biases, taps, if weight8 { 1 << 22 } else { 1 << 30 })?;
                // The strip visitor uses byte pitches. Only complete output
                // rows may be split between workers when batching borders.
                let depthwise = if groups == c
                    && c == oc
                    && c.is_multiple_of(8)
                    && !activation8
                    && !weight8
                    && taps <= 9
                    && dilation == 1
                    && h >= kernel[0]
                    && w >= kernel[1]
                    && pad[0] < kernel[0]
                    && pad[1] < kernel[1]
                {
                    Some(Conv2d::new(
                        Image {
                            channels: c * 2,
                            ..spec.input()
                        },
                        c * 2,
                        kernel,
                        stride,
                        pad,
                        c * 2,
                    )?)
                } else {
                    None
                };
                let pixels = depthwise.map_or(1, |spec| spec.output().width);
                let work = RowWork::new(pixels * oc * aw, taps.div_ceil(aw));
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    work,
                    |backend, first, out| {
                        if let Some(bytes) = depthwise
                            && backend.depthwise16(
                                &Depthwise16 {
                                    bytes,
                                    first_row: first,
                                    input: bytemuck::cast_slice(input),
                                    weights,
                                    biases,
                                    shifts,
                                    rounding: round,
                                    relu,
                                },
                                out,
                            )
                        {
                            return Ok(());
                        }
                        let first = first * pixels;
                        let out: &mut [u8] = bytemuck::cast_slice_mut(out);
                        if !weight8
                            && !activation8
                            && groups == 1
                            && dilation == 1
                            && c == 3
                            && kernel == [3, 3]
                            && rgb_windows(spec, input, first, out, |input, part| {
                                let n = input.len() / 64;
                                let mut padded = super::Aligned([0u8; 64]);
                                for (ch, filter) in weights.chunks_exact(54).enumerate() {
                                    padded.0[..54].copy_from_slice(filter);
                                    let channel = Pointwise16 {
                                        input,
                                        input_stride: 64,
                                        filter: &padded.0,
                                        bias: i64::from_le_bytes(
                                            biases[ch * 8..][..8].try_into().unwrap(),
                                        ),
                                        shift: shifts[ch] as i8,
                                        rounding: round,
                                        relu,
                                        output_stride: oc * 2,
                                    };
                                    if !backend.pointwise16(
                                        &channel,
                                        &mut part[ch * 2..][..(n - 1) * oc * 2 + 2],
                                    ) {
                                        // The ordinary loop below rewrites the entire band.
                                        return false;
                                    }
                                }
                                true
                            })
                        {
                            return Ok(());
                        }
                        for (ch, raw) in biases.chunks_exact(8).enumerate() {
                            let bias = i64::from_le_bytes(raw.try_into().unwrap());
                            let group = ch / (oc / groups);
                            let ow = spec.output().width;
                            let filter = &weights[ch * taps * ww..][..taps * ww];
                            if !weight8
                                && !activation8
                                && groups == 1
                                && kernel[0] == 1
                                && (kernel[1] == 1 || h == 1)
                                && dilation == 1
                                && stride == [1, 1]
                                && pad == [0, 0]
                                && !out.is_empty()
                            {
                                let count = out.len() / (oc * 2);
                                let channel = Pointwise16 {
                                    input: &input[first * c * 2..]
                                        [..(count - 1) * c * 2 + filter.len()],
                                    input_stride: c * 2,
                                    filter,
                                    bias,
                                    shift: shifts[ch] as i8,
                                    rounding: round,
                                    relu,
                                    output_stride: oc * 2,
                                };
                                if backend.pointwise16(
                                    &channel,
                                    &mut out[ch * 2..][..(count - 1) * oc * 2 + 2],
                                ) {
                                    continue;
                                }
                            }
                            for (p, pixel) in out.chunks_exact_mut(oc * aw).enumerate() {
                                let p = first + p;
                                let mut sum = bias;
                                let y = p / ow * stride[0];
                                let x = p % ow * stride[1];
                                for ky in 0..kernel[0] {
                                    let iy = (y + ky).wrapping_sub(pad[0]);
                                    if iy >= h {
                                        continue;
                                    }
                                    // Unpadded segments of a dense filter row are
                                    // contiguous even when the window is clipped.
                                    if groups == 1 && dilation == 1 && c >= 8 {
                                        let skip = pad[1].saturating_sub(x);
                                        let left = x.saturating_sub(pad[1]);
                                        let cols = kernel[1]
                                            .saturating_sub(skip)
                                            .min(w.saturating_sub(left));
                                        if cols == 0 {
                                            continue;
                                        }
                                        let base = (iy * w + left) * c;
                                        let tap = (ky * kernel[1] + skip) * c;
                                        if let Some(partial) = backend.wide_dot(
                                            &input[base * aw..][..cols * c * aw],
                                            &filter[tap * ww..][..cols * c * ww],
                                            [aw, ww],
                                        ) {
                                            sum += partial;
                                            continue;
                                        }
                                    }
                                    for kx in 0..kernel[1] {
                                        let ix = (x + kx * dilation).wrapping_sub(pad[1]);
                                        if ix >= w {
                                            continue;
                                        }
                                        let base = (iy * w + ix) * c + group * ic;
                                        let tap = (ky * kernel[1] + kx) * ic;
                                        if ic >= 8
                                            && let Some(partial) = backend.wide_dot(
                                                &input[base * aw..][..ic * aw],
                                                &filter[tap * ww..][..ic * ww],
                                                [aw, ww],
                                            )
                                        {
                                            sum += partial;
                                            continue;
                                        }
                                        for k in 0..ic {
                                            let v = if weight8 {
                                                i16::from(filter[tap + k] as i8)
                                            } else {
                                                sample(filter, tap + k)
                                            };
                                            sum += i64::from(if activation8 {
                                                i16::from(input[base + k] as i8)
                                            } else {
                                                sample(input, base + k)
                                            }) * i64::from(v);
                                        }
                                    }
                                }
                                let v = shifted(sum, shifts[ch] as i8, round);
                                let v = if relu { v.max(0) } else { v };
                                if activation8 {
                                    pixel[ch] = v.clamp(-128, 127) as u8;
                                } else {
                                    pixel[2 * ch..][..2].copy_from_slice(&v.to_le_bytes());
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_projection_bias_extremes_and_unaligned_tables() {
        for radius in [0, 1 << 22, 80 << 30, 1 << 62, (1 << 62) + 1, i64::MAX] {
            let mut table = [0u8; 65];
            for top in 0..=255u8 {
                for low in [0, (1i64 << 56) - 1] {
                    let value = (i64::from(top) << 56) | low;
                    let valid =
                        value.checked_sub(radius).is_some() && value.checked_add(radius).is_some();
                    for offset in [0, 1] {
                        let data = &mut table[offset..][..64];
                        data.fill(0);
                        data[56..].copy_from_slice(&value.to_le_bytes());
                        assert_eq!(check_bias_bound(data, 1, radius).is_ok(), valid);
                    }
                }
            }
        }
        assert_eq!(
            check_bias_bound(&[0; 8], 2, 1 << 62),
            Err(Error::SizeOverflow)
        );
    }

    #[test]
    fn projection_mass_limits_include_rounding_and_the_last_lane() {
        let mut bank = [0u8; 16 * 512];
        let mut bias = [0; 64];
        for row in bank.chunks_exact_mut(16) {
            row[14..].copy_from_slice(&i16::MIN.to_le_bytes());
        }
        assert!(fits_40bit_projection(&bank[..16 * 510], &bias));
        assert!(!fits_40bit_projection(&bank[..16 * 511], &bias));
        assert!(!fits_40bit_projection(&bank, &bias));
        bank[16 * 510..].fill(0);
        assert!(fits_40bit_projection(&bank, &bias));
        bias[56..].copy_from_slice(&(-(1i64 << 30)).to_le_bytes());
        assert!(!fits_40bit_projection(&bank, &bias));
        bias[56..].copy_from_slice(&i64::MIN.to_le_bytes());
        assert!(!fits_40bit_projection(&bank[..16], &bias));
        assert!(!fits_40bit_projection(&bank[1..], &[0; 64]));
        assert!(!fits_40bit_projection(&bank, &[]));
    }

    #[test]
    fn wide_shifts_cover_negative_ties_extreme_shifts_and_saturation() {
        let cases = [
            (-3, 1, -1, -2),
            (-5, 1, -2, -2),
            (5, 1, 3, 2),
            (i64::MIN, 63, -1, -1),
            (i64::MIN, 64, 0, 0),
            (1 << 62, 63, 1, 0),
            (i64::MAX, 63, 1, 1),
            (2, -127, i16::MAX, i16::MAX),
            (-1, -128, i16::MIN, i16::MIN),
        ];
        for (v, shift, up, even) in cases {
            assert_eq!(shifted(v, shift, Rounding::HalfUp), up);
            assert_eq!(shifted(v, shift, Rounding::HalfEven), even);
        }
    }

    #[test]
    fn little_endian_samples_round_across_byte_boundaries_in_an_unaligned_arena() {
        let op = WideOp::Requant {
            src: Span { start: 1, len: 6 },
            dst: Span { start: 8, len: 3 },
            input16: true,
            output16: false,
            shift: 8,
        };
        let mut arena = [0i8; 11];
        for (dst, v) in arena[1..7].chunks_exact_mut(2).zip([-384i16, 384, 32767]) {
            dst.copy_from_slice(bytemuck::cast_slice(&v.to_le_bytes()));
        }
        super::super::Op::Wide(op)
            .execute(&[], Rounding::HalfEven, &mut arena)
            .unwrap();
        assert_eq!(&arena[8..], &[-2, 2, 127]);
        super::super::Op::Wide(op)
            .execute(&[], Rounding::HalfUp, &mut arena)
            .unwrap();
        assert_eq!(&arena[8..], &[-1, 2, 127]);
    }
    #[test]
    fn word_to_word_rounding_agrees_on_all_signed_samples() {
        for mode in [Rounding::HalfUp, Rounding::HalfEven] {
            for shift in [
                i8::MIN,
                -16,
                -8,
                -1,
                0,
                1,
                2,
                3,
                4,
                6,
                7,
                8,
                9,
                10,
                14,
                15,
                16,
                31,
                63,
                64,
                i8::MAX,
            ] {
                for v in i16::MIN..=i16::MAX {
                    assert_eq!(rescale(v, shift, mode), shifted(i64::from(v), shift, mode));
                }
            }
        }
    }
}
