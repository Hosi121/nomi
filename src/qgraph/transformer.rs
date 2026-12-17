//! Quantized normalization and rotary embeddings for transformer blocks.
use super::{
    BlockKernel, RowExecutor, RowWork,
    wide::{round_f32, shifted},
};
use crate::{
    Error,
    graph::{Span, separate},
    quant::Rounding,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum TransformerOp {
    LayerNorm {
        src: Span,
        dst: Span,
        gain: Span,
        bias: Span,
        wide: bool,
        input_scale: f32,
        gain_scale: f32,
        bias_scale: f32,
        epsilon: f32,
    },
    Rotary {
        src: Span,
        dst: Span,
        cos: Span,
        sin: Span,
        width: u32,
        shift: i8,
    },
    /// One coefficient sequence per head. Write full groups of sixteen
    /// positions as [width, 16] for the following attention dots.
    RotaryKeys {
        src: Span,
        dst: Span,
        cos: Span,
        sin: Span,
        width: u32,
        shift: i8,
    },
}

fn load(data: &[u8], i: usize) -> i32 {
    i32::from(i16::from_le_bytes([data[2 * i], data[2 * i + 1]]))
}

/// FP32 coefficients prepared once in the calling task and borrowed by
/// both workers. Each magnitude is bounded by 2^15 * 2^32.
pub struct ScaledNorm<'a>(&'a [[f32; 2]]);

impl ScaledNorm<'_> {
    pub fn pairs(&self) -> &[[f32; 2]] {
        self.0
    }
}

const MAX_NORM_CHANNELS: usize = 256;

// Allocate the 2 KiB table only on the caller's stack and only when the
// selected backend will use it. The synchronous executor joins both bands
// before the table goes out of scope.
#[inline(never)]
fn with_scaled_norm<T>(
    a: &[u8],
    b: &[u8],
    wide: bool,
    scales: [f32; 2],
    run: impl FnOnce(Option<ScaledNorm<'_>>) -> T,
) -> T {
    let n = a.len() / (1 + usize::from(wide));
    let mut coefficients = [[0.; 2]; MAX_NORM_CHANNELS];
    for (i, pair) in coefficients[..n].iter_mut().enumerate() {
        let value = |d: &[u8]| {
            if wide {
                load(d, i)
            } else {
                i32::from(d[i] as i8)
            }
        };
        *pair = [value(a) as f32 * scales[0], value(b) as f32 * scales[1]];
    }
    run(Some(ScaledNorm(&coefficients[..n])))
}

fn moments(row: &[i8], wide: bool) -> (i32, i64) {
    // At most 65535 samples. The signed sum fits i32 even
    // for INT16. Only the wider squares require i64.
    let mut sum = 0i32;
    let squares = if wide {
        let mut total = 0i64;
        for v in row.chunks_exact(2) {
            let z = i32::from(i16::from_le_bytes([v[0] as u8, v[1] as u8]));
            sum += z;
            total += i64::from(z * z);
        }
        total
    } else {
        let mut total = 0i32;
        for &v in row {
            let z = i32::from(v);
            sum += z;
            total += z * z;
        }
        i64::from(total)
    };
    (sum, squares)
}

impl TransformerOp {
    pub(super) fn execute<K: BlockKernel>(
        self,
        bank: &[u8],
        round: Rounding,
        arena: &mut [i8],
        backend: &K,
        executor: &impl RowExecutor<K>,
    ) -> Result<(), Error> {
        match self {
            Self::LayerNorm {
                src,
                dst,
                gain,
                bias,
                wide,
                input_scale,
                gain_scale,
                bias_scale,
                epsilon,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let a = gain.read(bank)?;
                let b = bias.read(bank)?;
                let bytes = 1 + usize::from(wide);
                let n = a.len() / bytes;
                if n == 0
                    || n > 65535
                    || a.len() != n * bytes
                    || a.len() != b.len()
                    || !x.len().is_multiple_of(a.len())
                    || x.len() != out.len()
                    || !(epsilon >= 0. && epsilon.is_finite())
                    || !input_scale.is_finite()
                    || !gain_scale.is_finite()
                    || !bias_scale.is_finite()
                {
                    return Err(Error::InvalidShape);
                }
                let inv = 1. / n as f32;
                let pitch = n * bytes;
                let mut run = |scaled: Option<ScaledNorm<'_>>| {
                    executor.run(
                        backend,
                        out,
                        RowWork::new(pitch, 6),
                        |kernel, first, band| {
                            let input = &x[first * pitch..][..band.len()];
                            for (row, y) in
                                input.chunks_exact(pitch).zip(band.chunks_exact_mut(pitch))
                            {
                                let (sum, squares) = kernel
                                    .row_moments(row, wide)
                                    .unwrap_or_else(|| moments(row, wide));
                                let mean = sum as f32 * inv;
                                let sum = i64::from(sum);
                                let var =
                                    crate::quant::accumulator_f32(n as i64 * squares - sum * sum)
                                        * (inv * inv);
                                let norm = (1.
                                    / super::sqrtf(var * (input_scale * input_scale) + epsilon))
                                    * input_scale;
                                if let Some(affine) = &scaled
                                    && kernel.normalize_scaled(row, affine, y, [mean, norm])
                                {
                                    continue;
                                }
                                let params = [mean, norm, gain_scale, bias_scale];
                                let done = match round {
                                    Rounding::HalfEven => {
                                        kernel.normalize_row(row, a, b, y, wide, params)
                                    }
                                    Rounding::HalfUp => {
                                        kernel.normalize_row_half_up(row, a, b, y, wide, params)
                                    }
                                };
                                if done {
                                    continue;
                                }
                                if wide {
                                    let row = bytemuck::cast_slice(row);
                                    for (j, o) in y.chunks_exact_mut(2).enumerate() {
                                        let v = ((load(row, j) as f32 - mean) * norm)
                                            * (load(a, j) as f32 * gain_scale)
                                            + load(b, j) as f32 * bias_scale;
                                        o.copy_from_slice(bytemuck::cast_slice(
                                            &round_f32(v, round).to_le_bytes(),
                                        ));
                                    }
                                } else {
                                    for (((&v, &gain), &bias), o) in row.iter().zip(a).zip(b).zip(y)
                                    {
                                        let z = ((f32::from(v) - mean) * norm)
                                            * (f32::from(gain as i8) * gain_scale)
                                            + f32::from(bias as i8) * bias_scale;
                                        *o = round.to_i8(z);
                                    }
                                }
                            }
                            Ok(())
                        },
                    )
                };
                // Share the two coefficient products across rows. Keep the
                // two remaining products and the addition separately rounded.
                if backend.uses_scaled_norm()
                    && round == Rounding::HalfEven
                    && n <= MAX_NORM_CHANNELS
                    && n.is_multiple_of(4)
                    && x.len() / pitch >= 8
                    && gain_scale.abs() <= (1u64 << 32) as f32
                    && bias_scale.abs() <= (1u64 << 32) as f32
                {
                    with_scaled_norm(a, b, wide, [gain_scale, bias_scale], run)?;
                } else {
                    run(None)?;
                }
            }
            Self::Rotary {
                src,
                dst,
                cos,
                sin,
                width,
                shift,
            }
            | Self::RotaryKeys {
                src,
                dst,
                cos,
                sin,
                width,
                shift,
            } => {
                let packed = matches!(self, Self::RotaryKeys { .. });
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let c = cos.read(bank)?;
                let s = sin.read(bank)?;
                let width = width as usize;
                if (packed && width != 64)
                    || width == 0
                    || !width.is_multiple_of(2)
                    || c.is_empty()
                    || !c.len().is_multiple_of(width)
                    || s.len() != c.len()
                    || x.len() != out.len()
                    || !x.len().is_multiple_of(c.len())
                {
                    return Err(Error::InvalidShape);
                }
                let half = width / 2;
                let rows = c.len() / width;
                // Two INT8 x INT16 products have magnitude at most 2^23.
                // The rounding offset for 1..31 bits also fits in a signed word.
                let narrow = |v: i32| {
                    if (1..=31).contains(&shift) {
                        let half = 1 << (shift - 1);
                        let correction =
                            i32::from(round == Rounding::HalfEven && (v >> shift) & 1 == 0);
                        ((v + half - correction) >> shift).clamp(-128, 127) as i8
                    } else {
                        shifted(i64::from(v), shift, round).clamp(-128, 127) as i8
                    }
                };
                let rotate = |kernel: &K, pos: usize, row: &[i8], y: &mut [i8]| {
                    let base = pos * half;
                    if round == Rounding::HalfEven
                        && (1..=31).contains(&shift)
                        && kernel.rotary_row(
                            row,
                            &c[base * 2..][..width],
                            &s[base * 2..][..width],
                            y,
                            shift as u8,
                        )
                    {
                        return;
                    }
                    let (lo, hi) = row.split_at(half);
                    let (left, right) = y.split_at_mut(half);
                    for j in 0..half {
                        let (cs, sn) = (load(c, base + j), load(s, base + j));
                        let (a, b) = (i32::from(lo[j]), i32::from(hi[j]));
                        left[j] = narrow(a * cs - b * sn);
                        right[j] = narrow(a * sn + b * cs);
                    }
                };
                let mut work = RowWork::new(width, 2);
                if packed {
                    work.rows_per_group = rows;
                }
                executor.run(backend, out, work, |kernel, first, band| {
                    let input = &x[first * width..][..band.len()];
                    if !packed {
                        for (i, (row, y)) in input
                            .chunks_exact(width)
                            .zip(band.chunks_exact_mut(width))
                            .enumerate()
                        {
                            rotate(kernel, (first + i) % rows, row, y);
                        }
                        return Ok(());
                    }
                    let mut scratch = super::Aligned([0i8; 64]);
                    for (h, dest) in band.chunks_exact_mut(c.len()).enumerate() {
                        let src = &input[h * c.len()..][..c.len()];
                        let full = rows / 16 * 16;
                        for (pos, row) in src.chunks_exact(width).enumerate() {
                            if pos >= full {
                                rotate(kernel, pos, row, &mut dest[pos * width..][..width]);
                            } else {
                                rotate(kernel, pos, row, &mut scratch.0);
                                let block = &mut dest[(pos / 16) * 1024..][..1024];
                                for (lanes, &x) in block.chunks_exact_mut(16).zip(&scratch.0) {
                                    lanes[pos % 16] = x;
                                }
                            }
                        }
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }
}
