//! Tiled FP32 attention using the CHW pointwise projection kernels.
use crate::{
    Error,
    conv::{self, PlaneExecutor},
};

#[cfg(any(
    all(feature = "esp32s3-fp", target_arch = "xtensa"),
    all(feature = "esp32p4-fp", target_arch = "riscv32")
))]
mod direct;
#[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
pub(super) use direct::normalize as normalize_columns;
#[cfg(feature = "attention-probe")]
pub(super) mod probe;

/// One unmasked attention head. Q, K, V and output are feature-major FP32.
/// Q, K and output have explicit physical strides. V is compact with `keys`
/// positions per channel. Only the first `queries` and `keys` positions are
/// logically present. The caller chooses the query tile and owns all storage.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedHead {
    pub queries: usize,
    pub keys: usize,
    pub depth: usize,
    pub channels: usize,
    pub q_stride: usize,
    pub k_stride: usize,
    pub out_stride: usize,
    pub tile: usize,
}

// On S3 an entire row shares the reciprocal refinement and one normalizer.
const S3_DIVISION: bool = cfg!(all(feature = "esp32s3-fp", target_arch = "xtensa"));

fn size(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::SizeOverflow)
}

impl ProjectedHead {
    /// Preferred number of queries per two-worker wave for a 64 by 64
    /// head on this target. S3 needs equal Q/K strides divisible by four
    /// and aligned inputs. P4 accepts compact rows of at least six keys
    /// or a stride padded to the next full six-key strip. Other layouts
    /// can still use this tile with the ordinary projection path.
    pub const fn preferred_tile_64() -> Option<usize> {
        if conv::POINTWISE_FMA {
            None
        } else if cfg!(all(feature = "esp32s3-fp", target_arch = "xtensa")) {
            Some(16)
        } else if cfg!(all(feature = "esp32p4-fp", target_arch = "riscv32")) {
            Some(24)
        } else {
            None
        }
    }

    /// Number of scratch FP32 elements for this target. Direct projections
    /// reuse one key-major matrix for both scores and probabilities.
    pub fn scratch_elements(self) -> Result<usize, Error> {
        if [
            self.queries,
            self.keys,
            self.depth,
            self.channels,
            self.tile,
        ]
        .contains(&0)
            || self.queries > self.q_stride
            || self.keys > self.k_stride
            || self.queries > self.out_stride
        {
            return Err(Error::InvalidShape);
        }
        size(self.depth, self.q_stride)?;
        size(self.depth, self.k_stride)?;
        size(self.channels, self.keys)?;
        size(self.channels, self.out_stride)?;
        #[cfg(any(
            all(feature = "esp32s3-fp", target_arch = "xtensa"),
            all(feature = "esp32p4-fp", target_arch = "riscv32")
        ))]
        if direct::candidate(self).is_some() {
            return size(self.tile, self.k_stride + direct::EXTRA);
        }
        self.transposed_elements()
    }

    fn transposed_elements(self) -> Result<usize, Error> {
        let rows = [self.depth, self.k_stride, self.keys, self.channels]
            .into_iter()
            .try_fold(0usize, |sum, n| sum.checked_add(n))
            .ok_or(Error::SizeOverflow)?;
        size(self.tile, rows)
    }

    /// Compute attention with separate FP32 multiply and add. Padding keys
    /// never enter softmax and padding output positions retain their values.
    pub fn run(
        self,
        [q, k, v]: [&[f32]; 3],
        output: &mut [f32],
        scratch: &mut [f32],
        scale: f32,
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        self.run_inner(Some(q), [k, v], output, scratch, scale, executor)
    }

    /// Replace each query with its attention output. A tile finishes reading
    /// all its query vectors before overwriting any of their positions.
    /// Keys and values remain independent and valid for every tile.
    pub fn run_in_place(
        self,
        [k, v]: [&[f32]; 2],
        queries: &mut [f32],
        scratch: &mut [f32],
        scale: f32,
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        self.run_inner(None, [k, v], queries, scratch, scale, executor)
    }

    fn validate_io(
        self,
        queries: Option<&[f32]>,
        [k, v]: [&[f32]; 2],
        output: &[f32],
    ) -> Result<(), Error> {
        if queries.is_none() && (self.depth != self.channels || self.q_stride != self.out_stride) {
            return Err(Error::InvalidShape);
        }
        if queries.is_some_and(|q| q.len() != self.depth * self.q_stride)
            || k.len() != self.depth * self.k_stride
            || v.len() != self.channels * self.keys
            || output.len() != self.channels * self.out_stride
        {
            return Err(Error::Length);
        }
        Ok(())
    }

    fn run_inner(
        self,
        queries: Option<&[f32]>,
        [k, v]: [&[f32]; 2],
        output: &mut [f32],
        scratch: &mut [f32],
        scale: f32,
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        let required = self.scratch_elements()?;
        self.validate_io(queries, [k, v], output)?;
        let scratch = scratch
            .get_mut(..required)
            .ok_or(Error::ScratchTooSmall { required })?;
        #[cfg(any(
            all(feature = "esp32s3-fp", target_arch = "xtensa"),
            all(feature = "esp32p4-fp", target_arch = "riscv32")
        ))]
        if let Some(kernel) = direct::candidate(self) {
            if direct::aligned(queries.unwrap_or(output), k) {
                kernel(self, queries, [k, v], output, scratch, scale, executor);
                return Ok(());
            }
            // Unaligned S3 callers can run a conventional half tile in the
            // same allocation, since keys <= k_stride and depth == channels.
            let half = Self {
                tile: self.tile / 2,
                ..self
            };
            return half.run_transposed(queries, [k, v], output, scratch, scale, executor);
        }
        self.run_transposed(queries, [k, v], output, scratch, scale, executor)
    }

    fn run_transposed(
        self,
        queries: Option<&[f32]>,
        [k, v]: [&[f32]; 2],
        output: &mut [f32],
        scratch: &mut [f32],
        scale: f32,
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        let (coefficients, rest) = scratch.split_at_mut(self.tile * self.depth);
        let (scores, rest) = rest.split_at_mut(self.tile * self.k_stride);
        let (probabilities, values) = rest.split_at_mut(self.tile * self.keys);
        let values = &mut values[..self.tile * self.channels];
        let normalize_on_read = self.k_stride > self.keys && !S3_DIVISION;
        for first in (0..self.queries).step_by(self.tile) {
            let count = (self.queries - first).min(self.tile);
            let q = queries.unwrap_or(output);
            for (channel, from) in q.chunks_exact(self.q_stride).enumerate() {
                for (j, &value) in from[first..][..count].iter().enumerate() {
                    coefficients[j * self.depth + channel] = value;
                }
            }
            let scores = &mut scores[..count * self.k_stride];
            project(
                k,
                &coefficients[..count * self.depth],
                scores,
                self.k_stride,
                executor,
            )?;
            executor.for_each(
                scores,
                self.k_stride,
                self.keys.saturating_mul(16),
                &mut || {},
                &|_, row| {
                    let (row, padding) = row.split_at_mut(self.keys);
                    let (sum, _bounded) = softmax_weights(row, scale, S3_DIVISION);
                    #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
                    if divide_scores(row, sum, _bounded) {
                        return;
                    }
                    // A padded row can carry its own divisor to the transpose.
                    // Keep a full FP32 division per element for exact rounding.
                    if normalize_on_read {
                        padding[0] = sum;
                    } else {
                        for score in row {
                            *score /= sum;
                        }
                    }
                },
            );
            self.transpose(scores, probabilities, normalize_on_read, executor);
            project(probabilities, v, values, self.tile, executor)?;
            for (dst, src) in output
                .chunks_exact_mut(self.out_stride)
                .zip(values.chunks_exact(self.tile))
            {
                dst[first..][..count].copy_from_slice(&src[..count]);
            }
        }
        Ok(())
    }

    // Give each worker whole key columns. Four adjacent reads per score
    // row keep the stores contiguous within four independent destinations.
    // A short final query tile only fills the live prefix of each column.
    fn transpose(
        self,
        scores: &[f32],
        probabilities: &mut [f32],
        normalize: bool,
        executor: &dyn PlaneExecutor,
    ) {
        let grouped = self.keys / 4 * 4;
        let (body, tail) = probabilities.split_at_mut(grouped * self.tile);
        if !body.is_empty() {
            executor.for_each(
                body,
                self.tile * 4,
                self.tile.saturating_mul(8),
                &mut || {},
                &|group, out| {
                    let (a, out) = out.split_at_mut(self.tile);
                    let (b, out) = out.split_at_mut(self.tile);
                    let (c, d) = out.split_at_mut(self.tile);
                    let columns = a.iter_mut().zip(b).zip(c).zip(d);
                    for (row, (((a, b), c), d)) in scores.chunks_exact(self.k_stride).zip(columns) {
                        let values = &row[group * 4..][..4];
                        if normalize {
                            let sum = row[self.keys];
                            *a = values[0] / sum;
                            *b = values[1] / sum;
                            *c = values[2] / sum;
                            *d = values[3] / sum;
                        } else {
                            *a = values[0];
                            *b = values[1];
                            *c = values[2];
                            *d = values[3];
                        }
                    }
                },
            );
        }
        for (i, column) in tail.chunks_exact_mut(self.tile).enumerate() {
            for (out, row) in column.iter_mut().zip(scores.chunks_exact(self.k_stride)) {
                *out = if normalize {
                    row[grouped + i] / row[self.keys]
                } else {
                    row[grouped + i]
                };
            }
        }
    }
}

// On S3 avoid writing every score back to PSRAM in the maximum pass.
// Positive finite scaling preserves order, including ties after rounding.
// For other scales compare the scaled values just as in ordinary attention.
#[inline(always)]
fn softmax_weights(row: &mut [f32], scale: f32, defer_scale: bool) -> (f32, bool) {
    softmax_strided(row, 1, scale, defer_scale)
}

#[inline(always)]
fn softmax_strided(row: &mut [f32], step: usize, scale: f32, defer_scale: bool) -> (f32, bool) {
    let mut max = f32::NEG_INFINITY;
    if defer_scale {
        if scale > 0. && scale.is_finite() {
            #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
            {
                max = nomi_esp_kernels::softmax::maximum_strided(row, step);
            }
            #[cfg(not(all(feature = "esp32s3-fp", target_arch = "xtensa")))]
            for &score in row.iter().step_by(step) {
                if score > max {
                    max = score;
                }
            }
            max *= scale;
        } else {
            for &score in row.iter().step_by(step) {
                max = max.max(score * scale);
            }
        }
    } else {
        for score in row.iter_mut().step_by(step) {
            *score *= scale;
            max = max.max(*score);
        }
    }
    weights_from_max(row, step, scale, defer_scale, max)
}

// Decoder scores have already been divided by sqrt(head). Reuse the peak
// accumulated during QK and keep both reductions in causal key order.
#[inline]
pub(crate) fn normalize_scores(row: &mut [f32], max: f32) {
    let (sum, _bounded) = weights_from_max(row, 1, 1., S3_DIVISION, max);
    #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
    if divide_scores(row, sum, _bounded) {
        return;
    }
    for x in row {
        *x /= sum;
    }
}

#[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
#[inline]
fn divide_scores(row: &mut [f32], sum: f32, bounded: bool) -> bool {
    if bounded {
        nomi_esp_kernels::softmax::divide_bounded(row, sum);
        true
    } else {
        nomi_esp_kernels::division::normalize(row, sum)
    }
}

#[inline(always)]
fn weights_from_max(
    row: &mut [f32],
    step: usize,
    scale: f32,
    defer_scale: bool,
    max: f32,
) -> (f32, bool) {
    // The S3 loop stops before the first out-of-range difference. Continue
    // the same ordered sum there, including underflow and exceptional inputs.
    #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
    let (done, mut sum) = if defer_scale {
        nomi_esp_kernels::softmax::prefix_strided(row, step, scale, max)
    } else {
        (0, 0.)
    };
    #[cfg(not(all(feature = "esp32s3-fp", target_arch = "xtensa")))]
    let (done, mut sum) = (0, 0.);
    for score in row.iter_mut().step_by(step).skip(done) {
        let scaled = if defer_scale { *score * scale } else { *score };
        *score = softmax_exp(scaled - max);
        sum += *score;
    }
    (
        sum,
        done == row.len().div_ceil(step) && (1.0..=16_777_216.0).contains(&sum),
    )
}

fn project(
    input: &[f32],
    weights: &[f32],
    output: &mut [f32],
    positions: usize,
    executor: &dyn PlaneExecutor,
) -> Result<(), Error> {
    output.fill(0.);
    if !conv::POINTWISE_FMA {
        return conv::accumulate_pointwise(input, weights, output, positions, executor);
    }
    // Attention retains the reference reduction even when a separate model
    // enables fused pointwise convolution through Cargo feature unification.
    let channels = input.len() / positions;
    executor.for_each(output, positions, input.len(), &mut || {}, &|row, dst| {
        for (&weight, values) in weights[row * channels..][..channels]
            .iter()
            .zip(input.chunks_exact(positions))
        {
            for (sum, &x) in dst.iter_mut().zip(values) {
                *sum += weight * x;
            }
        }
    });
    Ok(())
}

/* origin: FreeBSD /usr/src/lib/msun/src/e_expf.c */
/*
 * Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
 */
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

// Specialization of libm 0.2.16 expf for ordinary negative differences.
// Leave tiny inputs, subnormal outputs and exceptional values to libm.
// The exponent update is exact throughout this interval.
#[inline(always)]
pub(crate) fn softmax_exp(x: f32) -> f32 {
    const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
    const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
    const P1: f32 = f32::from_bits(0x3e2a_aa8f);
    const P2: f32 = f32::from_bits(0xbb35_5215);
    let bits = x.to_bits();
    // At 0xbeb17218 and 0xbf851592 this reduction picks the adjacent
    // exponent. Both give the same rounded result (exhaustively checked).
    let k = if (0xb900_0001..=0xc2a0_0000).contains(&bits) {
        #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
        {
            nomi_esp_kernels::softmax::exp_shift(x)
        }
        #[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
        {
            -(nomi_esp_kernels::trunc_unsigned(0.5 - core::f32::consts::LOG2_E * x) as i32)
        }
        #[cfg(not(any(
            all(feature = "esp32s3-fp", target_arch = "xtensa"),
            all(feature = "esp32p4-fp", target_arch = "riscv32")
        )))]
        {
            (core::f32::consts::LOG2_E * x - 0.5) as i32
        }
    } else {
        return libm::expf(x);
    };
    let hi = x - k as f32 * LN2_HI;
    let lo = k as f32 * LN2_LO;
    let r = hi - lo;
    let rr = r * r;
    let c = r - rr * (P1 + rr * P2);
    #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
    let term = nomi_esp_kernels::division::quotient(r * c, 2. - c);
    #[cfg(not(all(feature = "esp32s3-fp", target_arch = "xtensa")))]
    let term = r * c / (2. - c);
    let y = 1. + (term - lo + hi);
    // |r| < 0.347 gives 0.7 < y < 1.42. -115 <= k <= 0,
    // so every scaled value remains a normal positive float.
    f32::from_bits(y.to_bits().wrapping_add((k as u32) << 23))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_weights_keep_libm_reduction_and_division_order() {
        let scores = [
            0.,
            -0.,
            -0.01,
            -1.,
            -0.5,
            -1e-8,
            -2.,
            -32.,
            -32.01,
            -80.,
            -92.,
            -106.,
            f32::NEG_INFINITY,
        ];
        for start in 0..scores.len() - 1 {
            let mut got = scores;
            let row = &mut got[start..];
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let raw = scores[start..].iter().map(|&x| libm::expf(x - peak));
            let sum = raw.clone().fold(0., |sum, x| sum + x);
            normalize_scores(row, peak);
            for (&x, expected) in row.iter().zip(raw) {
                assert_eq!(x.to_bits(), (expected / sum).to_bits());
            }
        }
    }

    #[test]
    fn scaling_once_after_the_maximum_preserves_weights_and_sum() {
        let eq = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        for scale in [
            0.,
            -0.,
            0.125,
            -0.25,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ] {
            for mut ordinary in [
                [-1., -0., 1., -12., 0., 1.],
                [-f32::MAX, f32::MIN_POSITIVE, 0., -0., f32::MAX, -f32::MAX],
                [f32::NEG_INFINITY, f32::NAN, -2., -1., -3., -0.],
                [f32::INFINITY; 6],
            ] {
                let mut deferred = ordinary;
                let (expected, _) = softmax_weights(&mut ordinary, scale, false);
                let (sum, _) = softmax_weights(&mut deferred, scale, true);
                assert!(eq(sum, expected));
                assert!(ordinary.into_iter().zip(deferred).all(|(a, b)| eq(a, b)));
            }
        }
    }

    #[test]
    fn softmax_exp_tracks_libm_across_reduction_boundaries() {
        for x in [
            0.,
            -0.,
            1.,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -88.,
            -104.,
            f32::NAN,
        ] {
            assert_eq!(softmax_exp(x).to_bits(), libm::expf(x).to_bits());
        }
        for boundary in [0xb900_0001u32, 0xbeb1_7218, 0xbf85_1593, 0xc2a0_0000] {
            for bits in boundary - 2..=boundary + 2 {
                let x = f32::from_bits(bits);
                assert_eq!(softmax_exp(x).to_bits(), libm::expf(x).to_bits());
            }
        }
        for k in 1..=116 {
            let boundary = (-(k as f32 + 0.5) * core::f32::consts::LN_2).to_bits();
            for bits in boundary - 3..=boundary + 3 {
                let x = f32::from_bits(bits);
                assert_eq!(softmax_exp(x).to_bits(), libm::expf(x).to_bits());
            }
        }
    }

    #[test]
    fn softmax_exp_matches_every_specialized_input_in_release() {
        let step = if cfg!(debug_assertions) { 4093 } else { 1 };
        for bits in (0xb900_0000..=0xc2a0_0001).step_by(step) {
            let x = f32::from_bits(bits);
            assert_eq!(softmax_exp(x).to_bits(), libm::expf(x).to_bits(), "{x}");
        }
    }
}
