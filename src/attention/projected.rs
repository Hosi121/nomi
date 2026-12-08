//! Tiled FP32 attention using the CHW pointwise projection kernels.
use crate::{
    Error,
    conv::{self, PlaneExecutor},
};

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

fn size(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::SizeOverflow)
}

impl ProjectedHead {
    /// Number of scratch FP32 elements. Each tile stores query coefficients,
    /// QK scores, transposed probabilities and the resulting value channels.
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
        let required = self.scratch_elements()?;
        if q.len() != self.depth * self.q_stride
            || k.len() != self.depth * self.k_stride
            || v.len() != self.channels * self.keys
            || output.len() != self.channels * self.out_stride
        {
            return Err(Error::Length);
        }
        let scratch = scratch
            .get_mut(..required)
            .ok_or(Error::ScratchTooSmall { required })?;
        let (coefficients, rest) = scratch.split_at_mut(self.tile * self.depth);
        let (scores, rest) = rest.split_at_mut(self.tile * self.k_stride);
        let (probabilities, values) = rest.split_at_mut(self.tile * self.keys);
        for first in (0..self.queries).step_by(self.tile) {
            let count = (self.queries - first).min(self.tile);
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
                    let row = &mut row[..self.keys];
                    let mut max = f32::NEG_INFINITY;
                    for score in row.iter_mut() {
                        *score *= scale;
                        max = max.max(*score);
                    }
                    let mut sum = 0.;
                    for score in row.iter_mut() {
                        *score = libm::expf(*score - max);
                        sum += *score;
                    }
                    for score in row {
                        *score /= sum;
                    }
                },
            );
            for (j, row) in scores.chunks_exact(self.k_stride).enumerate() {
                for (column, &score) in probabilities.chunks_exact_mut(self.tile).zip(row) {
                    column[j] = score;
                }
            }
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
