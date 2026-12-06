//! Exact unmasked FP32 attention for channel-major vision tensors.
//! Each matrix multiply follows the original reduction order.
use crate::Error;

pub const QUERY_TILE: usize = 4;

/// Q and K are [heads, depth, positions], V and output are [heads, channels, positions].
#[derive(Clone, Copy)]
pub struct Shape {
    pub heads: usize,
    pub depth: usize,
    pub channels: usize,
    pub queries: usize,
    pub keys: usize,
}

impl Shape {
    pub fn run(
        self,
        [q, k, v]: [&[f32]; 3],
        out: &mut [f32],
        scratch: &mut [f32],
        scale: f32,
        mut checkpoint: impl FnMut(),
    ) -> Result<(), Error> {
        let Self {
            heads,
            depth,
            channels,
            queries,
            keys,
        } = self;
        let extent = |a, b| {
            heads
                .checked_mul(a)
                .and_then(|x| x.checked_mul(b))
                .ok_or(Error::SizeOverflow)
        };
        if [heads, depth, channels, queries, keys].contains(&0) {
            return Err(Error::InvalidShape);
        }
        if q.len() != extent(depth, queries)?
            || k.len() != extent(depth, keys)?
            || v.len() != extent(channels, keys)?
            || out.len() != extent(channels, queries)?
        {
            return Err(Error::Length);
        }
        let required = keys.checked_mul(QUERY_TILE).ok_or(Error::SizeOverflow)?;
        let tile = scratch
            .get_mut(..required)
            .ok_or(Error::ScratchTooSmall { required })?;
        let (rows, _) = tile.as_chunks_mut::<QUERY_TILE>();
        for head in 0..heads {
            let q = &q[head * depth * queries..][..depth * queries];
            let k = &k[head * depth * keys..][..depth * keys];
            let v = &v[head * channels * keys..][..channels * keys];
            let out = &mut out[head * channels * queries..][..channels * queries];
            for col in (0..queries).step_by(QUERY_TILE) {
                checkpoint();
                let n = (queries - col).min(QUERY_TILE);
                rows.fill([0.; QUERY_TILE]);
                for (qr, kr) in q.chunks_exact(queries).zip(k.chunks_exact(keys)) {
                    let mut qs = [0.; QUERY_TILE];
                    qs[..n].copy_from_slice(&qr[col..col + n]);
                    for (scores, &key) in rows.iter_mut().zip(kr) {
                        for lane in 0..QUERY_TILE {
                            scores[lane] += qs[lane] * key;
                        }
                    }
                }
                let mut maxima = [f32::NEG_INFINITY; QUERY_TILE];
                for scores in &mut *rows {
                    for lane in 0..QUERY_TILE {
                        scores[lane] *= scale;
                        maxima[lane] = maxima[lane].max(scores[lane]);
                    }
                }
                let mut sums = [0.; QUERY_TILE];
                for scores in &mut *rows {
                    for lane in 0..QUERY_TILE {
                        scores[lane] = libm::expf(scores[lane] - maxima[lane]);
                        sums[lane] += scores[lane];
                    }
                }
                for scores in &mut *rows {
                    for lane in 0..QUERY_TILE {
                        scores[lane] /= sums[lane];
                    }
                }
                for (values, dest) in v.chunks_exact(keys).zip(out.chunks_exact_mut(queries)) {
                    let mut acc = [0.; QUERY_TILE];
                    for (&value, scores) in values.iter().zip(&*rows) {
                        for lane in 0..QUERY_TILE {
                            acc[lane] += value * scores[lane];
                        }
                    }
                    dest[col..col + n].copy_from_slice(&acc[..n]);
                }
            }
        }
        Ok(())
    }
}
