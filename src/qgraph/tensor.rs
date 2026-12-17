//! Portable tensor operations used between quantized transformer blocks.
use super::{
    BlockKernel, RowExecutor, RowWork, product,
    wide::{Binary, Operand, product_shift, round_f32},
};
use crate::{
    Error,
    graph::{Span, separate},
    quant::{Rounding, requantize},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum TensorOp {
    Reduce {
        src: Span,
        dst: Span,
        axis_len: u32,
        inner: u32,
        wide: bool,
        factor: f32,
    },
    Bilinear {
        src: Span,
        dst: Span,
        hwc: [u32; 3],
        output: [u32; 2],
    },
    Broadcast {
        left: Span,
        right: Operand,
        dst: Span,
        shape: [u32; 5],
        lhs: [u32; 5],
        rhs: [u32; 5],
        kind: Binary,
        wide: bool,
        scale: f32,
    },
    Clip {
        src: Span,
        dst: Span,
        low: i16,
        high: i16,
    },
    Logit {
        src: Span,
        dst: Span,
        input_scale: f32,
        output_scale: f32,
        epsilon: f32,
    },
    Softmax16 {
        src: Span,
        dst: Span,
        width: u32,
        tables: Span,
    },
    Quantize16 {
        src: Span,
        dst: Span,
        scale: f32,
    },
}

pub(super) fn read(data: &[u8], i: usize, wide: bool) -> i32 {
    if wide {
        i32::from(i16::from_le_bytes([data[2 * i], data[2 * i + 1]]))
    } else {
        i32::from(data[i] as i8)
    }
}
fn store(out: &mut [u8], value: f32, round: Rounding) {
    if out.len() == 2 {
        out.copy_from_slice(&round_f32(value, round).to_le_bytes())
    } else {
        out[0] = round.to_i8(value) as u8
    }
}

// One dense row of pairs, scaled or translated by a single pair or by
// a different scalar per pair. Preserve the INT16 product's conversion to
// FP32 before scaling. Shifting the integer product can change a tie.
fn broadcast_pairs(
    input: &[u8],
    factors: &[u8],
    out: &mut [u8],
    per_pair: bool,
    op: impl Fn(i16, i16) -> i16,
) {
    let input = input.as_chunks::<4>().0;
    let out = out.as_chunks_mut::<4>().0;
    let write = |dst: &mut [u8; 4], &[a, b, c, d]: &[u8; 4], x, y| {
        let l = op(i16::from_le_bytes([a, b]), x);
        let r = op(i16::from_le_bytes([c, d]), y);
        dst[..2].copy_from_slice(&l.to_le_bytes());
        dst[2..].copy_from_slice(&r.to_le_bytes());
    };
    if per_pair {
        for ((dst, src), &v) in out.iter_mut().zip(input).zip(factors.as_chunks::<2>().0) {
            let x = i16::from_le_bytes(v);
            write(dst, src, x, x);
        }
    } else {
        let x = i16::from_le_bytes([factors[0], factors[1]]);
        let y = i16::from_le_bytes([factors[2], factors[3]]);
        for (dst, src) in out.iter_mut().zip(input) {
            write(dst, src, x, y);
        }
    }
}

fn coord(i: usize, size: usize, target: usize, round: Rounding) -> (usize, usize, i32) {
    let p = ((i as f32 + 0.5) * (size as f32 / target as f32) - 0.5).clamp(0., (size - 1) as f32);
    let start = p as usize;
    (
        start,
        (start + 1).min(size - 1),
        i32::from(round_f32((1. - (p - start as f32)) * 16384., round)),
    )
}

// For an even power-of-two magnification the horizontal half-pixel phases
// between adjacent samples are 1, 3, ..., 2s-1 in units of 1/(2s). Vertical
// coefficients also have denominator 2s. When (2s)^2 divides 16384, none
// of the four products needs a Q14 correction. Keep both passes unrounded.
fn resize_narrow(
    input: &[i8],
    [h, w, c]: [usize; 3],
    scale: usize,
    first: usize,
    out: &mut [i8],
    round: Rounding,
) {
    let pitch = w * c;
    let edge = scale / 2 * c;
    let unit = (scale * 2) as i32;
    let shift = (unit.trailing_zeros() * 2) as i8;
    for (row, line) in out.chunks_exact_mut(pitch * scale).enumerate() {
        let (a, b, weight) = coord(first + row, h, h * scale, round);
        let top = &input[a * pitch..][..pitch];
        let bottom = &input[b * pitch..][..pitch];
        let above = weight >> (14 - shift / 2);
        let column = |i| i32::from(top[i]) * above + i32::from(bottom[i]) * (unit - above);
        let (left, rest) = line.split_at_mut(edge);
        let (middle, right) = rest.split_at_mut(rest.len() - edge);
        for channel in 0..c {
            let mut prev = column(channel);
            let start = requantize(prev * unit, shift, round);
            for p in left.chunks_exact_mut(c) {
                p[channel] = start;
            }
            for (x, group) in middle.chunks_exact_mut(scale * c).enumerate() {
                let next = column((x + 1) * c + channel);
                let step = next - prev;
                let mut sum = prev * unit + step;
                for p in group.chunks_exact_mut(c) {
                    p[channel] = requantize(sum, shift, round);
                    sum += 2 * step;
                }
                prev = next;
            }
            let end = requantize(prev * unit, shift, round);
            for p in right.chunks_exact_mut(c) {
                p[channel] = end;
            }
        }
    }
}

impl TensorOp {
    pub(super) fn execute<K: BlockKernel>(
        self,
        bank: &[u8],
        round: Rounding,
        arena: &mut [i8],
        backend: &K,
        executor: &impl RowExecutor<K>,
    ) -> Result<(), Error> {
        let arena = bytemuck::cast_slice_mut::<i8, u8>(arena);
        match self {
            Self::Reduce {
                src,
                dst,
                axis_len,
                inner,
                wide,
                factor,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let x = pre.get(src)?;
                let n = axis_len as usize;
                let stride = inner as usize;
                let bytes = 1 + usize::from(wide);
                let row = product(&[n, stride, bytes])?;
                if !x.len().is_multiple_of(row) || x.len() / n != out.len() || !factor.is_finite() {
                    return Err(Error::Length);
                }
                // A pair of contiguous byte planes can be averaged without
                // a floating conversion or an i64 accumulator. The signed
                // floor is exact and only odd sums need tie handling.
                if !wide && n == 2 && factor == 0.5 && x.len() == row {
                    let (a, b) = x.split_at(stride);
                    let up = i16::from(round == Rounding::HalfUp);
                    return executor.run(
                        backend,
                        bytemuck::cast_slice_mut(out),
                        RowWork::new(1, 1),
                        |_, first, band| {
                            for (o, (&l, &r)) in
                                band.iter_mut().zip(a[first..].iter().zip(&b[first..]))
                            {
                                let sum = i16::from(l as i8) + i16::from(r as i8);
                                let floor = sum >> 1;
                                *o = (floor + (sum & 1 & (floor | up))) as i8;
                            }
                            Ok(())
                        },
                    );
                }
                for (row, output) in x
                    .chunks_exact(row)
                    .zip(out.chunks_exact_mut(stride * bytes))
                {
                    for (j, o) in output.chunks_exact_mut(bytes).enumerate() {
                        let sum: i64 = (0..n)
                            .map(|r| i64::from(read(row, r * stride + j, wide)))
                            .sum();
                        store(o, crate::quant::accumulator_f32(sum) * factor, round);
                    }
                }
            }
            Self::Bilinear {
                src,
                dst,
                hwc,
                output,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let x = pre.get(src)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let [oh, ow] = output.map(|v| v as usize);
                if x.len() != product(&[h, w, c])? || out.len() != product(&[oh, ow, c])? {
                    return Err(Error::Length);
                }
                let scale = ow / w;
                if c <= 4
                    && matches!(scale, 2 | 4 | 8 | 16 | 32 | 64)
                    && w * scale == ow
                    && h.checked_mul(scale) == Some(oh)
                    && oh.max(ow) <= 1 << 23
                {
                    let input = bytemuck::cast_slice(x);
                    return executor.run(
                        backend,
                        bytemuck::cast_slice_mut(out),
                        RowWork::new(ow * c, 4),
                        |_, first, rows| {
                            resize_narrow(input, [h, w, c], scale, first, rows, round);
                            Ok(())
                        },
                    );
                }
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(c, 4),
                    |kernel, first, band| {
                        for (local, pixel) in band.chunks_exact_mut(c).enumerate() {
                            let i = first + local;

                            let (y0, y1, wy) = coord(i / ow, h, oh, round);
                            let (x0, x1, wx) = coord(i % ow, w, ow, round);
                            let mut taps = [
                                wy * wx,
                                wy * (16384 - wx),
                                (16384 - wy) * wx,
                                (16384 - wy) * (16384 - wx),
                            ]
                            .map(|v| (v + 8192) >> 14);
                            let mut largest = 0;
                            for j in 1..4 {
                                if taps[j] > taps[largest] {
                                    largest = j
                                }
                            }
                            taps[largest] += 16384 - taps.iter().sum::<i32>();
                            let offsets =
                                [y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1].map(|v| v * c);
                            // If all corrected Q14 taps are multiples of 256, the
                            // same interpolation is exact with signed Q6 weights.
                            if taps
                                .iter()
                                .all(|&t| t & 255 == 0 && i8::try_from(t >> 8).is_ok())
                            {
                                let rows = [0, 1, 2, 3].map(|k| {
                                    (
                                        bytemuck::cast_slice(&x[offsets[k]..][..c]),
                                        (taps[k] >> 8) as i8,
                                    )
                                });
                                if kernel.bilinear_i8(&rows, round, pixel) {
                                    continue;
                                }
                            } else if c.is_multiple_of(16)
                                && taps.iter().all(|&t| t & 63 == 0 && (0..16384).contains(&t))
                            {
                                let rows = [0, 1, 2, 3].map(|k| {
                                    (
                                        bytemuck::cast_slice(&x[offsets[k]..][..c]),
                                        (taps[k] >> 6) as u8,
                                    )
                                });
                                if kernel.bilinear_q8(&rows, round, pixel) {
                                    continue;
                                }
                            }
                            for (j, o) in pixel.iter_mut().enumerate() {
                                let sum: i32 = (0..4)
                                    .map(|k| i32::from(x[offsets[k] + j] as i8) * taps[k])
                                    .sum();
                                *o = requantize(sum, 14, round);
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::Broadcast {
                left,
                right,
                dst,
                shape,
                lhs,
                rhs,
                kind,
                wide,
                scale,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let a = pre.get(left)?;
                let b = match right {
                    Operand::Tensor(s) => pre.get(s)?,
                    Operand::Constant(s) => s.read(bank)?,
                };
                let bytes = 1 + usize::from(wide);
                let dims = shape.map(|v| v as usize);
                if product(&dims)?.checked_mul(bytes) != Some(out.len()) || !scale.is_finite() {
                    return Err(Error::Length);
                }
                for (steps, span) in [(lhs, a), (rhs, b)] {
                    let last = dims
                        .iter()
                        .zip(steps)
                        .try_fold(0usize, |offset, (&d, s)| {
                            offset.checked_add((d - 1).checked_mul(s as usize)?)
                        })
                        .ok_or(Error::SizeOverflow)?;
                    if last >= span.len() / bytes {
                        return Err(Error::Length);
                    }
                }
                // Group adjacent pairs into rows when exactly one operand
                // broadcasts across one of the last two axes. Swap only
                // commutative operations, after checking both input spans.
                let pair_op = wide && dims[4] == 2 && matches!(kind, Binary::Add | Binary::Mul);
                let (a, b, lhs, rhs) = if pair_op && rhs[3..] == [2, 1] {
                    (b, a, rhs, lhs)
                } else {
                    (a, b, lhs, rhs)
                };
                let pairs = pair_op && lhs[3..] == [2, 1] && matches!(rhs[3..], [0, 1] | [1, 0]);
                let axes = if pairs { 3 } else { 4 };
                let pitch = if pairs { dims[3] * 4 } else { dims[4] * bytes };
                // A signed byte product and a power-of-two scale are exact
                // in f32. INT16 products can already have lost low bits.
                let row_shift = if !wide
                    && matches!(kind, Binary::Mul)
                    && round == Rounding::HalfEven
                    && lhs[4] == 1
                    && rhs[4] == 0
                {
                    product_shift(scale)
                } else {
                    None
                };
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(pitch, 4),
                    |kernel, first, band| {
                        let band = bytemuck::cast_slice_mut::<i8, u8>(band);
                        for (local, output) in band.chunks_exact_mut(pitch).enumerate() {
                            let (mut pos, mut ai, mut bi) = (first + local, 0, 0);
                            for j in (0..axes).rev() {
                                let ix = pos % dims[j];
                                pos /= dims[j];
                                ai += ix * lhs[j] as usize;
                                bi += ix * rhs[j] as usize;
                            }
                            if pairs {
                                let row = &a[2 * ai..][..pitch];
                                let factors = &b[2 * bi..];
                                let per_pair = rhs[3] == 1;
                                if matches!(kind, Binary::Add) {
                                    broadcast_pairs(
                                        row,
                                        factors,
                                        output,
                                        per_pair,
                                        i16::saturating_add,
                                    );
                                } else {
                                    broadcast_pairs(row, factors, output, per_pair, |x, y| {
                                        round_f32(
                                            (i32::from(x) * i32::from(y)) as f32 * scale,
                                            round,
                                        )
                                    });
                                }
                                continue;
                            }
                            if let Some(shift) = row_shift {
                                let row = bytemuck::cast_slice(&a[ai..][..pitch]);
                                if kernel.mix_i8(
                                    &[(row, b[bi] as i8)],
                                    shift,
                                    bytemuck::cast_slice_mut(output),
                                ) {
                                    continue;
                                }
                            }
                            for (i, o) in output.chunks_exact_mut(bytes).enumerate() {
                                let l = read(a, ai + i * lhs[4] as usize, wide);
                                let r = read(b, bi + i * rhs[4] as usize, wide);
                                let v = match kind {
                                    Binary::Add => (l + r) as f32,
                                    Binary::Sub => (l - r) as f32,
                                    Binary::Mul => (l * r) as f32 * scale,
                                    Binary::Div => l as f32 / r as f32 * scale,
                                };
                                store(o, v, round);
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::Clip {
                src,
                dst,
                low,
                high,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let x = pre.get(src)?;
                if x.len() != out.len() || !out.len().is_multiple_of(2) || low > high {
                    return Err(Error::InvalidShape);
                }
                let vectors = out.len() / 16 * 16;
                if vectors != 0 {
                    executor.run(
                        backend,
                        bytemuck::cast_slice_mut(&mut out[..vectors]),
                        RowWork::new(16, 1),
                        |backend, first, band| {
                            let input = &x[first * 16..][..band.len()];
                            let dest = bytemuck::cast_slice_mut(band);
                            if !backend.clip16(input, dest, low, high) {
                                clip(input, dest, low, high);
                            }
                            Ok(())
                        },
                    )?;
                }
                clip(&x[vectors..], &mut out[vectors..], low, high);
            }
            Self::Logit {
                src,
                dst,
                input_scale,
                output_scale,
                epsilon,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let x = pre.get(src)?;
                if x.len() != out.len()
                    || !out.len().is_multiple_of(2)
                    || !(epsilon > 0. && epsilon < 1.)
                {
                    return Err(Error::InvalidShape);
                }
                for (i, o) in out.chunks_exact_mut(2).enumerate() {
                    let p = (read(x, i, true) as f32 * input_scale).clamp(0., 1.);
                    store(
                        o,
                        libm::logf(p.max(epsilon) / (1. - p).max(epsilon)) * output_scale,
                        round,
                    );
                }
            }
            Self::Softmax16 {
                src,
                dst,
                width,
                tables,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let x = pre.get(src)?;
                let w = width as usize;
                let table: &[f32] = bytemuck::try_cast_slice(tables.read(bank)?)
                    .map_err(|_| Error::InvalidModel)?;
                let n = product(&[w, 2])?;
                if table.len() != 512
                    || !x.len().is_multiple_of(n)
                    || x.len().checked_mul(2) != Some(out.len())
                {
                    return Err(Error::Length);
                }
                // Keep each FP32 reduction in key order. A band consists
                // of complete, independent rows even for odd widths.
                let pitch = product(&[w, 4])?;
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(pitch, 8),
                    |_, first, band| {
                        let input = &x[first * n..][..band.len() / 2];
                        let output = bytemuck::cast_slice_mut::<i8, u8>(band);
                        for (row, dst) in input.chunks_exact(n).zip(output.chunks_exact_mut(pitch))
                        {
                            let row = row.as_chunks::<2>().0;
                            let dst = dst.as_chunks_mut::<4>().0;
                            let peak = row
                                .iter()
                                .map(|&x| i16::from_le_bytes(x))
                                .max()
                                .ok_or(Error::Length)?;
                            let mut sum = 0.;
                            for (&v, o) in row.iter().zip(&mut *dst) {
                                let diff = peak.abs_diff(i16::from_le_bytes(v)) as usize;
                                let e = table[diff % 256] * table[256 + diff / 256];
                                sum += e;
                                *o = e.to_le_bytes();
                            }
                            let inv = 1. / sum;
                            for o in dst {
                                *o = (f32::from_le_bytes(*o) * inv).to_le_bytes();
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::Quantize16 { src, dst, scale } => {
                let (pre, out) = separate(arena, dst)?;
                let x = pre.get(src)?;
                if !x.len().is_multiple_of(4) || x.len() / 2 != out.len() {
                    return Err(Error::Length);
                }
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(2, 4),
                    |_, first, band| {
                        let input = &x[first * 4..][..band.len() * 2];
                        let output = bytemuck::cast_slice_mut::<i8, u8>(band);
                        for (&v, o) in input
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(output.as_chunks_mut::<2>().0)
                        {
                            *o = round_f32(f32::from_le_bytes(v) * scale, round).to_le_bytes();
                        }
                        Ok(())
                    },
                )?;
            }
        }
        Ok(())
    }
}

fn clip(input: &[u8], out: &mut [u8], low: i16, high: i16) {
    for (src, dst) in input.chunks_exact(2).zip(out.chunks_exact_mut(2)) {
        let value = i16::from_le_bytes([src[0], src[1]]);
        dst.copy_from_slice(&value.clamp(low, high).to_le_bytes());
    }
}
