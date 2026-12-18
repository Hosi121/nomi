//! A sparse 3×3 patch reuses its nonzero input terms across 64 filters.
//! Sampling chooses the implementation. Only an exact zero can skip a term.
use super::{Error, Fp32, Layer, PlaneExecutor};
use core::ops::Range;

const OUTPUTS: usize = 64;
const TILE: usize = 128;

/// An independent CHW band, including the input halo needed by its output rows.
/// Use [`Layer::sparse_band`] to check the shape and decide if packing pays off.
pub struct SparseBand<'a> {
    input: &'a [f32],
    weights: &'a [f32],
    bias: &'a [f32],
    width: usize,
    height: usize,
    first: usize,
    count: usize,
}

impl Layer<'_, Fp32<'_>> {
    /// Select an ordered FP32 spatial projection when enough inputs are zero.
    /// A dense band, an unsupported shape or an invalid input returns `None`.
    /// The caller can always use [`Layer::run_band_scheduled`] instead.
    pub fn sparse_band<'a>(
        &'a self,
        input: &'a [f32],
        rows: Range<usize>,
    ) -> Option<SparseBand<'a>> {
        let s = self.shape;
        if s.groups != 1
            || s.kernel != [3; 2]
            || s.padding != [1; 2]
            || s.stride != [1; 2]
            || s.output.channels != OUTPUTS
            || s.input.channels > 64
            || self.math.use_silu
        {
            return None;
        }
        let halo = s.input_rows(rows.clone()).ok()?;
        let width = s.input.width;
        let plane = width * halo.len();
        if input.len() != plane * s.input.channels {
            return None;
        }
        // Spread samples over the whole band. The P4 dense spatial kernel
        // already shares samples between filters. At 35% zeros it still
        // beats packing, while S3 benefits from the sparse path.
        let step = plane.div_ceil(16);
        let samples = input.iter().step_by(step);
        let threshold = if cfg!(target_arch = "riscv32") {
            44
        } else {
            30
        };
        let needed = (samples.len() * threshold).div_ceil(100);
        if samples.filter(|x| x.to_bits() << 1 == 0).count() < needed {
            return None;
        }
        // Zero times a nonfinite weight can be NaN. A negative-zero seed
        // can become +0 on the very first addition. Keep both on the dense path.
        let bias = self.math.bias;
        if bias
            .iter()
            .any(|v| !v.is_finite() || v.to_bits() == (-0.0f32).to_bits())
            || self.weights.iter().any(|v| !v.is_finite())
            || input.iter().any(|v| !v.is_finite())
        {
            return None;
        }
        Some(SparseBand {
            input,
            weights: self.weights,
            bias,
            width,
            height: halo.len(),
            first: rows.start - halo.start,
            count: rows.len() * width,
        })
    }
}

impl SparseBand<'_> {
    fn tile(&self) -> usize {
        self.count.div_ceil(2).min(TILE)
    }

    fn worker(&self) -> usize {
        let pairs = 2 * (self.weights.len() / OUTPUTS);
        self.tile() * OUTPUTS + pairs.next_multiple_of(4)
    }

    /// Number of FP32 elements for transposed weights and two private tiles.
    /// Supply 16-byte aligned scratch on S3.
    pub fn scratch_elements(&self) -> usize {
        self.weights.len() + 2 * self.worker()
    }

    /// Compute in input-channel and tap order, returning output as CHW.
    pub fn run(
        &self,
        output: &mut [f32],
        scratch: &mut [f32],
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        if output.len() != self.count * OUTPUTS {
            return Err(Error::Length);
        }
        let required = self.scratch_elements();
        let scratch = scratch
            .get_mut(..required)
            .ok_or(Error::ScratchTooSmall { required })?;
        #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
        if !scratch.as_ptr().addr().is_multiple_of(16) {
            return Err(Error::InvalidShape);
        }
        let (matrix, workers) = scratch.split_at_mut(self.weights.len());
        let taps = matrix.len() / OUTPUTS;
        executor.for_each(matrix, OUTPUTS, OUTPUTS * 2, &mut || {}, &|i, row| {
            for (dst, src) in row.iter_mut().zip(self.weights.chunks_exact(taps)) {
                *dst = src[i];
            }
        });
        let tile = self.tile();
        let unit = self.worker();
        let plane = self.height * self.width;
        for start in (0..self.count).step_by(2 * tile) {
            let count = (self.count - start).min(2 * tile);
            let half = count.div_ceil(2);
            executor.for_each(
                workers,
                unit,
                half * taps * OUTPUTS,
                &mut || {},
                &|i, row| {
                    let (out, terms) = row.split_at_mut(OUTPUTS * tile);
                    let len = (count - i * half).min(half);
                    for (r, dst) in out.chunks_exact_mut(OUTPUTS).take(len).enumerate() {
                        dst.copy_from_slice(self.bias);
                        let pixel = start + i * half + r;
                        let offsets = self.offsets(pixel);
                        accumulate(dst, matrix, self.input, plane, offsets, terms);
                    }
                },
            );
            for (k, dst) in output.chunks_exact_mut(self.count).enumerate() {
                for (i, row) in workers.chunks_exact(unit).enumerate() {
                    let offset = start + i * half;
                    let len = (count - i * half).min(half);
                    for (out, px) in dst[offset..][..len]
                        .iter_mut()
                        .zip(row.chunks_exact(OUTPUTS))
                    {
                        *out = px[k];
                    }
                }
            }
        }
        Ok(())
    }

    fn offsets(&self, pixel: usize) -> [usize; 9] {
        let x = pixel % self.width;
        let y = pixel / self.width + self.first;
        let mut offsets = [usize::MAX; 9];
        for (dy, taps) in offsets.chunks_exact_mut(3).enumerate() {
            let yy = (y + dy).wrapping_sub(1);
            if yy < self.height {
                let center = yy * self.width + x;
                if x > 0 {
                    taps[0] = center - 1;
                }
                taps[1] = center;
                if x + 1 < self.width {
                    taps[2] = center + 1;
                }
            }
        }
        offsets
    }
}

#[cfg(any(
    all(feature = "esp32s3-fp", target_arch = "xtensa"),
    all(feature = "esp32p4-fp", target_arch = "riscv32")
))]
use nomi_esp_kernels::sparse64 as accumulate;

#[cfg(not(any(
    all(feature = "esp32s3-fp", target_arch = "xtensa"),
    all(feature = "esp32p4-fp", target_arch = "riscv32")
)))]
fn accumulate(
    out: &mut [f32],
    matrix: &[f32],
    source: &[f32],
    plane: usize,
    offsets: [usize; 9],
    _: &mut [f32],
) {
    let mut rows = matrix.chunks_exact(OUTPUTS);
    for channel in source.chunks_exact(plane) {
        for (i, row) in offsets.into_iter().zip(rows.by_ref()) {
            if let Some(&x) = channel.get(i)
                && x != 0.
            {
                for (sum, &w) in out.iter_mut().zip(row) {
                    *sum += w * x;
                }
            }
        }
    }
}
