//! Two independent query groups per wave. Each worker writes scores in
//! the order needed by PV, then normalizes and consumes them in place.
use super::{PlaneExecutor, ProjectedHead, conv, project};

const DEPTH: usize = 64;
const S3: bool = cfg!(target_arch = "xtensa");
// The Q packing area becomes the PV result. P4 also carries one maximum
// per query from the dot-product kernel to softmax.
pub(super) const EXTRA: usize = if S3 { DEPTH } else { DEPTH + 1 };

fn supports_layout(h: ProjectedHead) -> bool {
    !conv::POINTWISE_FMA
        && h.depth == DEPTH
        && h.channels == DEPTH
        && if S3 {
            h.q_stride == h.k_stride && h.k_stride.is_multiple_of(4)
        } else {
            // Only compact rows may use the overlapping last strip.
            // Otherwise a preceding strip could include a padded key in max.
            h.k_stride >= 6
                && (h.k_stride == h.keys
                    || (h.k_stride.is_multiple_of(6) && h.k_stride - h.keys < 6))
        }
}

type Candidate =
    fn(ProjectedHead, Option<&[f32]>, [&[f32]; 2], &mut [f32], &mut [f32], f32, &dyn PlaneExecutor);

pub(super) fn candidate(h: ProjectedHead) -> Option<Candidate> {
    if !supports_layout(h) {
        return None;
    }
    match h.tile {
        #[cfg(target_arch = "xtensa")]
        16 => Some(run::<8>),
        #[cfg(all(feature = "attention-probe", target_arch = "xtensa"))]
        32 => Some(run::<16>),
        #[cfg(all(feature = "attention-probe", target_arch = "xtensa"))]
        64 => Some(run::<32>),
        #[cfg(any(feature = "attention-probe", target_arch = "riscv32"))]
        48 => Some(run::<24>),
        #[cfg(target_arch = "riscv32")]
        24 => Some(run::<12>),
        #[cfg(all(feature = "attention-probe", target_arch = "riscv32"))]
        72 => Some(run::<36>),
        #[cfg(all(feature = "attention-probe", target_arch = "riscv32"))]
        96 => Some(run::<48>),
        _ => None,
    }
}

pub(super) fn aligned(q: &[f32], k: &[f32]) -> bool {
    !S3 || (q.as_ptr().addr() | k.as_ptr().addr()) & 15 == 0
}

fn run<const PITCH: usize>(
    h: ProjectedHead,
    queries: Option<&[f32]>,
    [k, v]: [&[f32]; 2],
    output: &mut [f32],
    scratch: &mut [f32],
    scale: f32,
    executor: &dyn PlaneExecutor,
) {
    debug_assert_eq!(h.tile, 2 * PITCH);
    let slab = scratch.len() / 2;
    let cost = h.keys.saturating_mul(2 * DEPTH * PITCH);
    for first in (0..h.queries).step_by(h.tile) {
        let active = (h.queries - first).min(h.tile);
        let work = &mut scratch[..slab * active.div_ceil(PITCH)];
        let q = queries.unwrap_or(output);
        executor.for_each(work, slab, cost, &mut || {}, &|group, tile| {
            let start = first + group * PITCH;
            let count = (h.queries - start).min(PITCH);
            let (values, scores) = tile.split_at_mut(DEPTH * PITCH);
            #[cfg(target_arch = "riscv32")]
            let query = pack(q, h.q_stride, start, count, values);
            #[cfg(target_arch = "xtensa")]
            let query = &q[start..];
            nomi_esp_kernels::scores64(scores, k, query, PITCH, count);
            normalize::<PITCH>(scores, h.keys, count, scale);
            // The outer dispatch already owns both workers. The validated
            // matrices have shapes [keys, PITCH], [64, keys], [64, PITCH].
            project(
                &scores[..h.keys * PITCH],
                v,
                values,
                PITCH,
                &conv::SerialPlanes,
            )
            .expect("complete attention value projection");
        });
        // Join before overwriting any live Q positions, including the two
        // workers' rounded groups of four at the end of a short wave.
        for (group, tile) in work.chunks_exact(slab).enumerate() {
            let start = first + group * PITCH;
            let count = (h.queries - start).min(PITCH);
            for (dst, values) in output
                .chunks_exact_mut(h.out_stride)
                .zip(tile.chunks_exact(PITCH))
            {
                dst[start..][..count].copy_from_slice(&values[..count]);
            }
        }
    }
}

#[cfg(target_arch = "riscv32")]
fn pack<'a>(q: &[f32], stride: usize, first: usize, count: usize, dst: &'a mut [f32]) -> &'a [f32] {
    for (i, group) in dst
        .chunks_exact_mut(4 * DEPTH)
        .take(count.div_ceil(4))
        .enumerate()
    {
        let n = (count - i * 4).min(4);
        for (lanes, row) in group.chunks_exact_mut(4).zip(q.chunks_exact(stride)) {
            lanes[..n].copy_from_slice(&row[first + i * 4..][..n]);
        }
    }
    dst
}

#[cfg(target_arch = "riscv32")]
fn normalize<const PITCH: usize>(scores: &mut [f32], keys: usize, count: usize, scale: f32) {
    let (data, maxima) = scores.split_at_mut(scores.len() - PITCH);
    let (rows, rest) = data.as_chunks_mut::<PITCH>();
    debug_assert!(rest.is_empty());
    let last = rows.len() - 6;
    let rows = &mut rows[..keys];
    for (j, &largest) in maxima[..count].iter().enumerate() {
        let max = if scale > 0. && scale.is_finite() {
            // The kernel skips the final strip to keep padding out of max.
            rows[last..].iter().fold(largest, |m, r| m.max(r[j])) * scale
        } else {
            rows.iter()
                .fold(f32::NEG_INFINITY, |m, r| m.max(r[j] * scale))
        };
        let mut sum = 0.;
        for row in rows.iter_mut() {
            let weight = super::softmax_exp(row[j] * scale - max);
            row[j] = weight;
            sum += weight;
        }
        for row in rows.iter_mut() {
            row[j] /= sum;
        }
    }
}

#[cfg(target_arch = "xtensa")]
pub(in crate::attention) fn normalize<const PITCH: usize>(
    scores: &mut [f32],
    keys: usize,
    count: usize,
    scale: f32,
) {
    for j in 0..count {
        let column = &mut scores[j..keys * PITCH];
        let (sum, bounded) = super::softmax_strided(column, PITCH, scale, true);
        if bounded {
            nomi_esp_kernels::softmax::divide_bounded_strided(column, PITCH, sum);
        } else {
            for score in column.iter_mut().step_by(PITCH) {
                *score /= sum;
            }
        }
    }
}
