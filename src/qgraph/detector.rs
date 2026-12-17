//! Quantized proposal selection, multi-scale sampling and box decoding.
use super::{
    RowExecutor, RowWork, product,
    tensor::read,
    wide::{Operand, round_f32, shifted},
};
use crate::{
    Error,
    graph::{Span, separate},
    quant::Rounding,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum DetectorOp {
    ProposalIndices {
        logits: Span,
        dst: Span,
        classes: u32,
    },
    Gather {
        indices: Span,
        source: Operand,
        dst: Span,
        cols: u32,
        wide: bool,
        out16: bool,
        anchor: bool,
        shift: i8,
    },
    TopValues {
        src: Span,
        dst: Span,
        cols: u32,
        k: u32,
    },
    Deformable {
        values: Span,
        locations: Span,
        probs: Span,
        dst: Span,
        levels: [[u32; 2]; 3],
        points: [u32; 3],
        heads: u32,
        width: u32,
        scales: [f32; 3],
    },
    GatedNorm {
        gate: Span,
        a: Span,
        b: Span,
        dst: Span,
        gamma: Span,
        beta: Span,
        sigmoid: Span,
        shift: u8,
        scales: [f32; 5],
        epsilon: f32,
    },
    Boxes {
        points: Span,
        distance: Span,
        dst: Span,
        scales: [f32; 3],
        reg_scale: f32,
    },
}

impl DetectorOp {
    pub(super) fn execute<K>(
        self,
        bank: &[u8],
        round: Rounding,
        arena: &mut [i8],
        backend: &K,
        executor: &impl RowExecutor<K>,
    ) -> Result<(), Error> {
        let arena = bytemuck::cast_slice_mut::<i8, u8>(arena);
        match self {
            Self::ProposalIndices {
                logits,
                dst,
                classes,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let scores = pre.get(logits)?;
                let c = classes as usize;
                if c == 0
                    || !scores.len().is_multiple_of(c)
                    || !out.len().is_multiple_of(4)
                    || out.len() / 4 > scores.len() / c
                {
                    return Err(Error::Length);
                }
                // Two passes over the scores implement a stable descending bucket sort.
                // Only the selected indices are materialized.
                let peak = |row: &[u8]| row.iter().map(|&v| v ^ 128).max().unwrap_or(0) as usize;
                let mut slots = [0usize; 256];
                for row in scores.chunks_exact(c) {
                    slots[peak(row)] += 1
                }
                let mut count = 0;
                for slot in slots.iter_mut().rev() {
                    let n = *slot;
                    *slot = count;
                    count += n;
                }
                for (i, row) in scores.chunks_exact(c).enumerate() {
                    let slot = &mut slots[peak(row)];
                    if *slot < out.len() / 4 {
                        out[4 * *slot..][..4].copy_from_slice(&(i as u32).to_le_bytes())
                    }
                    *slot += 1;
                }
            }
            Self::Gather {
                indices,
                source,
                dst,
                cols,
                wide,
                out16,
                anchor,
                shift,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let ids = pre.get(indices)?;
                let data = match source {
                    Operand::Tensor(s) => pre.get(s)?,
                    Operand::Constant(s) => s.read(bank)?,
                };
                let cols = cols as usize;
                let row = product(&[cols, 1 + usize::from(wide)])?;
                let ow = 1 + usize::from(out16);
                if !ids.len().is_multiple_of(4)
                    || !data.len().is_multiple_of(row)
                    || product(&[ids.len() / 4, cols, ow])? != out.len()
                {
                    return Err(Error::Length);
                }
                for (index, dst) in ids.chunks_exact(4).zip(out.chunks_exact_mut(cols * ow)) {
                    let j = u32::from_le_bytes([index[0], index[1], index[2], index[3]]) as usize;
                    if j >= data.len() / row {
                        return Err(Error::InvalidShape);
                    }
                    let src = &data[j * row..][..row];
                    for (i, o) in dst.chunks_exact_mut(ow).enumerate() {
                        let value = read(src, i, wide);
                        let code = if anchor && value == if wide { 32767 } else { 127 } {
                            i16::MAX
                        } else {
                            shifted(i64::from(value), shift, round)
                        };
                        if out16 {
                            o.copy_from_slice(&code.to_le_bytes())
                        } else {
                            o[0] = code.clamp(-128, 127) as u8
                        }
                    }
                }
            }
            Self::TopValues { src, dst, cols, k } => {
                let (pre, out) = separate(arena, dst)?;
                let x = pre.get(src)?;
                let c = cols as usize;
                let k = k as usize;
                let row = product(&[2, c])?;
                if k == 0
                    || k > c
                    || !x.len().is_multiple_of(row)
                    || product(&[x.len() / row, k, 2])? != out.len()
                {
                    return Err(Error::Length);
                }
                for (row, top) in x.chunks_exact(row).zip(out.chunks_exact_mut(2 * k)) {
                    for (i, v) in row.chunks_exact(2).enumerate() {
                        let v = i16::from_le_bytes([v[0], v[1]]);
                        let used = k.min(i);
                        let pos = (0..used)
                            .find(|&j| i32::from(v) > read(top, j, true))
                            .unwrap_or(used);
                        if pos < k {
                            let end = used.min(k - 1);
                            top.copy_within(2 * pos..2 * end, 2 * (pos + 1));
                            top[2 * pos..][..2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            Self::Boxes {
                points,
                distance,
                dst,
                scales,
                reg_scale,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let p = pre.get(points)?;
                let d = pre.get(distance)?;
                if p.len() != out.len()
                    || d.len() != out.len()
                    || !out.len().is_multiple_of(8)
                    || !(reg_scale > 0. && reg_scale.is_finite())
                {
                    return Err(Error::InvalidShape);
                }
                for ((p, d), o) in p
                    .chunks_exact(8)
                    .zip(d.chunks_exact(8))
                    .zip(out.chunks_exact_mut(8))
                {
                    for axis in 0..2 {
                        let center = read(p, axis, true) as f32 * scales[0];
                        let unit = read(p, axis + 2, true) as f32 * scales[0] * (1. / reg_scale);
                        let lo = center
                            - (0.5 * reg_scale + read(d, axis, true) as f32 * scales[1]) * unit;
                        let hi = center
                            + (0.5 * reg_scale + read(d, axis + 2, true) as f32 * scales[1]) * unit;
                        for (j, v) in [(axis, (lo + hi) * 0.5), (axis + 2, hi - lo)] {
                            o[2 * j..][..2]
                                .copy_from_slice(&round_f32(v * scales[2], round).to_le_bytes());
                        }
                    }
                }
            }
            Self::GatedNorm {
                gate,
                a,
                b,
                dst,
                gamma,
                beta,
                sigmoid,
                shift,
                scales,
                epsilon,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let (g, a, b) = (pre.get(gate)?, pre.get(a)?, pre.get(b)?);
                let gamma = gamma.read(bank)?;
                let beta = beta.read(bank)?;
                let table: &[f32] = bytemuck::try_cast_slice(sigmoid.read(bank)?)
                    .map_err(|_| Error::InvalidModel)?;
                let c = gamma.len() / 2;
                if !(1..=256).contains(&c)
                    || gamma.len() != 2 * c
                    || beta.len() != gamma.len()
                    || a.len() != out.len()
                    || b.len() != out.len()
                    || !out.len().is_multiple_of(c * 2)
                    || out.len().checked_mul(2) != Some(g.len())
                    || table.is_empty()
                    || shift > 15
                {
                    return Err(Error::Length);
                }
                let [a, b, g, gamma, beta] = [a, b, g, gamma, beta].map(|x| x.as_chunks::<2>().0);
                let decode = |x| f32::from(i16::from_le_bytes(x));
                // Division by a power of two is exact for the 15-bit
                // interpolation remainder. Share its reciprocal across rows.
                let mask = (1usize << shift) - 1;
                let unit = 1. / (1 << shift) as f32;
                let sig = |word| {
                    let q = i16::from_le_bytes(word);
                    let abs = usize::from(q.unsigned_abs());
                    let i = abs >> shift;
                    let last = table.len() - 1;
                    let s = if i >= last {
                        table[last]
                    } else {
                        let frac = (abs & mask) as f32 * unit;
                        table[i] + (table[i + 1] - table[i]) * frac
                    };
                    if q < 0 { 1. - s } else { s }
                };
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(c * 2, 12),
                    |_, first, band| {
                        let mut mixed = [0.; 256];
                        let inv_c = 1. / c as f32;
                        for (row, y) in bytemuck::cast_slice_mut::<i8, u8>(band)
                            .chunks_exact_mut(2 * c)
                            .enumerate()
                        {
                            let base = (first + row) * c;
                            let a = &a[base..][..c];
                            let b = &b[base..][..c];
                            let (ga, gb) = g[2 * base..][..2 * c].split_at(c);
                            let mut sum = 0.;
                            for (j, m) in mixed[..c].iter_mut().enumerate() {
                                let xa = decode(a[j]) * scales[0];
                                let xb = decode(b[j]) * scales[1];
                                *m = sig(ga[j]) * xa + sig(gb[j]) * xb;
                                sum += *m;
                            }
                            let mean = sum * inv_c;
                            let sq = mixed[..c].iter().fold(0., |sum, &v| {
                                let d = v - mean;
                                sum + d * d
                            });
                            let inv = 1. / super::sqrtf(sq * inv_c + epsilon);
                            for (j, o) in y.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                                let gain = decode(gamma[j]) * scales[2];
                                let bias = decode(beta[j]) * scales[3];
                                let value = (mixed[j] - mean) * inv * gain + bias;
                                *o = round_f32(value * scales[4], round).to_le_bytes();
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Self::Deformable {
                values,
                locations,
                probs,
                dst,
                levels,
                points,
                heads,
                width,
                scales,
            } => {
                let (pre, out) = separate(arena, dst)?;
                let v = pre.get(values)?;
                let loc = pre.get(locations)?;
                let probs = pre.get(probs)?;
                let (heads, width) = (heads as usize, width as usize);
                let channels = product(&[heads, width])?;
                let mut npos = 0usize;
                let mut samples = 0usize;
                for (level, &p) in levels.iter().zip(&points) {
                    npos = npos
                        .checked_add(product(&level.map(|v| v as usize))?)
                        .ok_or(Error::SizeOverflow)?;
                    samples = samples.checked_add(p as usize).ok_or(Error::SizeOverflow)?
                }
                if width > 64
                    || v.len() != product(&[npos, channels])?
                    || !out.len().is_multiple_of(product(&[2, channels])?)
                {
                    return Err(Error::Length);
                }
                let rows = out.len() / (2 * width);
                if loc.len() != product(&[rows, samples, 4])? || probs.len() != loc.len() {
                    return Err(Error::Length);
                }
                let loc = loc.as_chunks::<4>().0;
                let probs = probs.as_chunks::<4>().0;
                // Each work row is one query/head pair. The band may begin
                // inside a query, so index both inputs by the absolute row.
                executor.run(
                    backend,
                    bytemuck::cast_slice_mut(out),
                    RowWork::new(width * 2, samples.saturating_mul(4)),
                    |_, first, band| {
                        for (local, y) in bytemuck::cast_slice_mut::<i8, u8>(band)
                            .chunks_exact_mut(2 * width)
                            .enumerate()
                        {
                            let row = first + local;
                            let mut acc = [0f32; 64];
                            let mut base = 0;
                            let mut point = row * samples;
                            let head = row % heads;
                            for ([h, w], p) in levels.into_iter().zip(points) {
                                let (w, h) = (w as usize, h as usize);
                                for _ in 0..p {
                                    let j = point;
                                    point += 1;
                                    let a = f32::from_le_bytes(probs[j]);
                                    let [x0, x1, y0, y1] = loc[j];
                                    let x = f32::from(i16::from_le_bytes([x0, x1]))
                                        * scales[1]
                                        * w as f32
                                        - 0.5;
                                    let y = f32::from(i16::from_le_bytes([y0, y1]))
                                        * scales[1]
                                        * h as f32
                                        - 0.5;
                                    if a == 0.
                                        || x <= -1.
                                        || y <= -1.
                                        || x >= w as f32
                                        || y >= h as f32
                                    {
                                        continue;
                                    }
                                    // The only negative cell still in the footprint is -1.
                                    let cell = |v: f32| if v < 0. { -1 } else { v as i32 };
                                    let (ix, iy) = (cell(x), cell(y));
                                    let (lx, rx) = (ix as f32 + 1. - x, x - ix as f32);
                                    let (ty, by) = (iy as f32 + 1. - y, y - iy as f32);
                                    // Interior taps share one origin and two strides. At an
                                    // edge a missing neighbor still contributes exactly zero.
                                    let weights = [lx * ty, lx * by, rx * ty, rx * by];
                                    let [(tl, a0), (bl, a1), (tr, a2), (br, a3)] = if (ix as usize)
                                        < w - 1
                                        && (iy as usize) < h - 1
                                    {
                                        let i = (base + iy as usize * w + ix as usize) * channels
                                            + head * width;
                                        let dy = w * channels;
                                        let offsets = [0, dy, channels, dy + channels];
                                        let data = &v[i..];
                                        core::array::from_fn(|k| {
                                            (&data[offsets[k]..][..width], weights[k] * scales[0])
                                        })
                                    } else {
                                        let cells = [
                                            (ix, iy),
                                            (ix, iy + 1),
                                            (ix + 1, iy),
                                            (ix + 1, iy + 1),
                                        ];
                                        core::array::from_fn(|k| {
                                            let (x, y) = cells[k];
                                            if (x as usize) < w && (y as usize) < h {
                                                let i = (base + y as usize * w + x as usize)
                                                    * channels
                                                    + head * width;
                                                (&v[i..][..width], weights[k] * scales[0])
                                            } else {
                                                (&[0; 64][..width], 0.)
                                            }
                                        })
                                    };
                                    // Use the same tap order for all independent channels.
                                    let mix = |p: u8, q: u8, r: u8, s: u8| {
                                        let mut value = f32::from(p as i8) * a0;
                                        value += f32::from(q as i8) * a1;
                                        value += f32::from(r as i8) * a2;
                                        value += f32::from(s as i8) * a3;
                                        a * value
                                    };
                                    let (blocks, tail) = acc[..width].as_chunks_mut::<8>();
                                    for (i, sums) in blocks.iter_mut().enumerate() {
                                        let [p, q, r, s] =
                                            [tl, bl, tr, br].map(|v| &v[i * 8..][..8]);
                                        for j in 0..8 {
                                            sums[j] += mix(p[j], q[j], r[j], s[j]);
                                        }
                                    }
                                    for (j, sum) in tail.iter_mut().enumerate() {
                                        let c = blocks.len() * 8 + j;
                                        *sum += mix(tl[c], bl[c], tr[c], br[c]);
                                    }
                                }
                                base += w * h;
                            }
                            for (v, o) in acc.iter().zip(y.chunks_exact_mut(2)) {
                                o.copy_from_slice(&round_f32(*v * scales[2], round).to_le_bytes())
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
