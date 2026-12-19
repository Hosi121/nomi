//! Use an integer sign bound to avoid FP32 work only where ReLU is exactly zero.
//! All remaining pixels keep their original FP32 products and summation order.
use super::{Error, Fp32, Image, Layer, POINTWISE_FMA, PlaneExecutor, pack_3x3};
use core::ops::Range;

const CHANNELS: usize = 32;
const TAPS: usize = CHANNELS * 9;
const STRIP: usize = 8;
const TILE: usize = 112;
const WEIGHT_WORDS: usize = CHANNELS * TAPS / 2;
const PATCH_WORDS: usize = STRIP * TAPS / 2;

#[cfg(any(
    all(feature = "esp32p4-fp", target_arch = "riscv32"),
    all(feature = "esp32s3-fp", target_arch = "xtensa")
))]
pub(super) use nomi_esp_kernels::relu as kernel;

#[cfg(not(any(
    all(feature = "esp32p4-fp", target_arch = "riscv32"),
    all(feature = "esp32s3-fp", target_arch = "xtensa")
)))]
pub(super) mod kernel {
    use super::STRIP;

    pub(in crate::conv) fn truncate(x: f32) -> i16 {
        x as i16
    }

    pub(in crate::conv) fn pack8(dst: &mut [i16], src: &[f32], pitch: usize, scale: f32) {
        for (row, values) in dst.chunks_exact_mut(STRIP).zip(src.chunks(pitch)) {
            for (d, &v) in row.iter_mut().zip(values) {
                *d = truncate(v * scale);
            }
        }
    }

    pub(in crate::conv) fn screen8(x: &[i16], weights: &[i16], shift: u32) -> i32 {
        let mut dots = [0i64; STRIP];
        for (row, &w) in x.chunks_exact(STRIP).zip(weights) {
            for (acc, &v) in dots.iter_mut().zip(row) {
                *acc += v as i64 * w as i64;
            }
        }
        (dots.into_iter().max().unwrap() >> shift) as i32
    }

    pub(in crate::conv) fn project8(
        dst: &mut [f32],
        src: &[f32],
        weights: &[f32],
        pitch: usize,
        bias: f32,
    ) {
        dst.fill(bias);
        for (row, &w) in src.chunks(pitch).zip(weights) {
            for (acc, &v) in dst.iter_mut().zip(row) {
                *acc += w * v;
            }
        }
    }
}

/// A 32→32 stride-one, zero-padded 3×3 FP32 convolution followed by ReLU.
/// Construct with [`Layer::relu_band`]. Only an entire negative strip can be skipped.
pub struct ReluBand<'a> {
    image: Image,
    rows: Range<usize>,
    input: &'a [f32],
    weights: &'a [f32],
    bias: &'a [f32],
    input_scale: f32,
    weight_scale: [f32; CHANNELS],
    maxima: [u32; CHANNELS],
    scaled_bias: [f32; CHANNELS],
}

pub(super) fn power(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) as u32) << 23)
}

// Cap the range so neither the scale nor the error bound can overflow.
// A NaN or infinity has exponent 128, so no nonfinite value passes.
pub(super) fn magnitude(values: &[f32]) -> u32 {
    values
        .iter()
        .map(|x| x.to_bits() & 0x7fff_ffff)
        .max()
        .unwrap()
}
fn exponent(bits: u32) -> Option<i32> {
    let e = ((bits >> 23) as i32 - 127).max(-32);
    (e <= 32).then_some(e)
}

impl Layer<'_, Fp32<'_>> {
    /// Prepare a sign test for this input band, including its halo. Use the
    /// ordinary convolution and ReLU if the shape or numeric range is unsupported.
    pub fn relu_band<'a>(&'a self, input: &'a [f32], rows: Range<usize>) -> Option<ReluBand<'a>> {
        let s = self.shape;
        if POINTWISE_FMA
            || s.groups != 1
            || s.input.channels != CHANNELS
            || s.output.channels != CHANNELS
            || s.kernel != [3; 2]
            || s.padding != [1; 2]
            || s.stride != [1; 2]
            || self.math.use_silu
        {
            return None;
        }
        let halo = s.input_rows(rows.clone()).ok()?;
        if input.len() != halo.len() * s.input.width * CHANNELS {
            return None;
        }
        // The input is scanned just once. Save the per-channel bounds
        // in the same units as the shared integer patch.
        let mut maxima = [0; CHANNELS];
        for (m, channel) in maxima
            .iter_mut()
            .zip(input.chunks_exact(halo.len() * s.input.width))
        {
            *m = magnitude(channel);
        }
        let ex = exponent(*maxima.iter().max()?)?;
        let input_scale = power(14 - ex);
        for m in &mut maxima {
            *m = (f32::from_bits(*m) * input_scale) as u32 + 1;
        }
        let mut weight_scale = [0.; CHANNELS];
        let mut scaled_bias = [0.; CHANNELS];
        for (i, w) in self.weights.chunks_exact(TAPS).enumerate() {
            let ew = exponent(magnitude(w))?;
            let b = self.math.bias[i] * power(28 - ex - ew);
            if !(-power(38)..=power(38)).contains(&b) {
                return None;
            }
            weight_scale[i] = power(14 - ew);
            scaled_bias[i] = b;
        }
        Some(ReluBand {
            image: s.input,
            rows,
            input,
            weights: self.weights,
            bias: self.math.bias,
            input_scale,
            weight_scale,
            maxima,
            scaled_bias,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Cutoff {
    shift: u32,
    limit: i32,
}

impl Cutoff {
    // Work in U = 2^(ex+ew-28), where 2^-92 <= U <= 2^36. The magnitudes
    // of the scaled operands are < 2^15. For each tap let X bound the
    // scaled input magnitude, and W be the truncated weight magnitude.
    // Then X*(W+1) bounds both product magnitudes, and X+W bounds
    // their difference, by expanding x*(w-trunc(w)) + (x-trunc(x))*trunc(w).
    fn new(maxima: &[u32; CHANNELS], weights: &[i16], scaled_bias: f32) -> Self {
        let mut products = 0i64;
        let mut truncation = 0i64;
        for (&x, taps) in maxima.iter().zip(weights.chunks_exact(9)) {
            let w = taps
                .iter()
                .map(|v| u32::from(v.unsigned_abs()))
                .sum::<u32>();
            products += i64::from(x) * i64::from(w + 9);
            truncation += i64::from(9 * x + w);
        }
        // Every integer prefix fits 40 bits. Use the smallest shift
        // preserving every signed lane, keeping the cutoff in i32 as well.
        let shift = (64 - products.leading_zeros()).saturating_sub(15).max(8);
        let bias = scaled_bias as i64;
        // Even a conservative prefix including the bias is < 2^40, so
        // each FP32 multiply costs <= 64 U and each add <= 2^16 U.
        // Use these coarse error bounds to bound every intermediate,
        // then charge the additions at that smaller magnitude. A unit
        // covers underflow, including a flushed subnormal input.
        let prefix = bias.abs() + 1 + products + TAPS as i64 * (64 + 65536);
        let rounding = TAPS as i64 * (64 + 1 + (prefix >> 24));
        // For D >> shift <= limit, D < (limit+1)*2^shift. The extra
        // unit bounds the fractional bias. This certifies strict negativity
        // even at either side of a shift boundary, without rounding D up.
        let limit = (((-bias - 1 - truncation - rounding) >> shift) - 1) as i32;
        Self { shift, limit }
    }
}

impl ReluBand<'_> {
    fn count(&self) -> usize {
        self.rows.len() * self.image.width
    }

    fn worker(pitch: usize) -> usize {
        PATCH_WORDS + pitch.div_ceil(2 * STRIP) * STRIP * CHANNELS
    }

    /// Scratch in FP32 elements, including room for alignment at any base.
    pub fn scratch_elements(&self) -> usize {
        let pitch = self.count().min(TILE).next_multiple_of(STRIP);
        3 + WEIGHT_WORDS + pitch * TAPS + 2 * Self::worker(pitch)
    }

    /// Write the rectified band in CHW order. Uncertain strips always run
    /// the full ordered FP32 convolution, including all 288 products.
    pub fn run(
        &self,
        output: &mut [f32],
        scratch: &mut [f32],
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        let n = self.count();
        if output.len() != n * CHANNELS {
            return Err(Error::Length);
        }
        let required = self.scratch_elements();
        if scratch.len() < required {
            return Err(Error::ScratchTooSmall { required });
        }
        let offset = scratch.as_ptr().align_offset(16);
        let (weights, rest) = scratch[offset..].split_at_mut(WEIGHT_WORDS);
        let packed = bytemuck::cast_slice_mut::<f32, i16>(weights);
        let mut cutoffs = [Cutoff::default(); CHANNELS];
        for (i, (filter, row)) in self
            .weights
            .chunks_exact(TAPS)
            .zip(packed.chunks_exact_mut(TAPS))
            .enumerate()
        {
            let scale = self.weight_scale[i];
            for (d, &v) in row.iter_mut().zip(filter) {
                *d = kernel::truncate(v * scale);
            }
            cutoffs[i] = Cutoff::new(&self.maxima, row, self.scaled_bias[i]);
        }
        for first in (0..n).step_by(TILE) {
            let count = (n - first).min(TILE);
            let pitch = count.next_multiple_of(STRIP);
            let (patch, tmp) = rest.split_at_mut(pitch * TAPS);
            pack_3x3(
                self.image,
                self.rows.clone(),
                self.input,
                first,
                pitch,
                patch,
                executor,
            )?;
            let half = pitch.div_ceil(2 * STRIP) * STRIP;
            let unit = Self::worker(pitch);
            let workers = &mut tmp[..unit * 2];
            executor.for_each(
                workers,
                unit,
                half * CHANNELS * TAPS,
                &mut || {},
                &|worker, buf| {
                    let (raw, values) = buf.split_at_mut(PATCH_WORDS);
                    let strip = bytemuck::cast_slice_mut::<f32, i16>(raw);
                    let start = worker * half;
                    for col in (start..(start + half).min(pitch)).step_by(STRIP) {
                        let src = &patch[col..];
                        kernel::pack8(strip, src, pitch, self.input_scale);
                        for (c, plane) in values.chunks_exact_mut(half).enumerate() {
                            let q = &packed[c * TAPS..][..TAPS];
                            let d = &mut plane[col - start..][..STRIP];
                            let cutoff = cutoffs[c];
                            if kernel::screen8(strip, q, cutoff.shift) <= cutoff.limit {
                                d.fill(0.);
                            } else {
                                let w = &self.weights[c * TAPS..][..TAPS];
                                kernel::project8(d, src, w, pitch, self.bias[c]);
                            }
                        }
                    }
                },
            );
            for (worker, buf) in workers.chunks_exact(unit).enumerate() {
                let start = worker * half;
                if start >= count {
                    break;
                }
                let len = half.min(count - start);
                for (dst, src) in output
                    .chunks_exact_mut(n)
                    .zip(buf[PATCH_WORDS..].chunks_exact(half))
                {
                    for (d, &v) in dst[first + start..][..len].iter_mut().zip(src) {
                        *d = v.max(0.);
                    }
                }
            }
        }
        Ok(())
    }
}
