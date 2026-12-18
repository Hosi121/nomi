//! Exact unmasked FP32 attention for channel-major vision tensors.
//! Each matrix multiply follows the original reduction order.
mod projected;

pub use projected::ProjectedHead;
pub(crate) use projected::normalize_scores;
#[cfg(feature = "attention-probe")]
pub use projected::probe::{AttentionPlan, ScoreOrder};

use crate::{Error, conv::PlaneExecutor};

pub const QUERY_TILE: usize = 4;
// Each worker reuses one score tile for up to four consecutive query tiles
// before joining. Thus a synchronization never requires all logits or outputs.
const TILES_PER_JOB: usize = 4;

/// Q and K are [heads, depth, positions], V and output are [heads, channels, positions].
#[derive(Clone, Copy)]
pub struct Shape {
    pub heads: usize,
    pub depth: usize,
    pub channels: usize,
    pub queries: usize,
    pub keys: usize,
}

struct Head<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    keys: usize,
    queries: usize,
}

impl Head<'_> {
    fn tile(
        &self,
        first: usize,
        rows: &mut [[f32; QUERY_TILE]],
        scale: f32,
        output: &mut [f32],
        stride: usize,
    ) {
        let n = (self.queries - first).min(QUERY_TILE);
        rows.fill([0.; QUERY_TILE]);
        for (qr, kr) in self
            .q
            .chunks_exact(self.queries)
            .zip(self.k.chunks_exact(self.keys))
        {
            let mut qs = [0.; QUERY_TILE];
            qs[..n].copy_from_slice(&qr[first..first + n]);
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
        for (values, dst) in self
            .v
            .chunks_exact(self.keys)
            .zip(output.chunks_mut(stride))
        {
            let mut acc = [0.; QUERY_TILE];
            for (&value, scores) in values.iter().zip(&*rows) {
                for lane in 0..QUERY_TILE {
                    acc[lane] += value * scores[lane];
                }
            }
            dst[..n].copy_from_slice(&acc[..n]);
        }
    }
}

struct Plan {
    tiles: usize,
    per_job: usize,
    cost: usize,
    scores: usize,
    worker: usize,
    scratch: usize,
}

impl Shape {
    fn size(&self, channels: usize, positions: usize) -> Result<usize, Error> {
        self.heads
            .checked_mul(channels)
            .and_then(|n| n.checked_mul(positions))
            .ok_or(Error::SizeOverflow)
    }

    fn validate(&self) -> Result<(), Error> {
        if [
            self.heads,
            self.depth,
            self.channels,
            self.queries,
            self.keys,
        ]
        .contains(&0)
        {
            return Err(Error::InvalidShape);
        }
        self.size(self.depth, self.queries)?;
        self.size(self.depth, self.keys)?;
        self.size(self.channels, self.keys)?;
        self.size(self.channels, self.queries)?;
        Ok(())
    }

    fn buffers(&self, [q, k, v]: [&[f32]; 3], out: &[f32]) -> Result<(), Error> {
        self.validate()?;
        if q.len() != self.size(self.depth, self.queries)?
            || k.len() != self.size(self.depth, self.keys)?
            || v.len() != self.size(self.channels, self.keys)?
            || out.len() != self.size(self.channels, self.queries)?
        {
            return Err(Error::Length);
        }
        Ok(())
    }

    fn head<'a>(self, [q, k, v]: [&'a [f32]; 3], index: usize) -> Head<'a> {
        let qlen = self.depth * self.queries;
        let klen = self.depth * self.keys;
        let vlen = self.channels * self.keys;
        Head {
            q: &q[index * qlen..][..qlen],
            k: &k[index * klen..][..klen],
            v: &v[index * vlen..][..vlen],
            keys: self.keys,
            queries: self.queries,
        }
    }

    fn plan(self, executor: &dyn PlaneExecutor) -> Result<Plan, Error> {
        self.validate()?;
        let scores = self
            .keys
            .checked_mul(QUERY_TILE)
            .ok_or(Error::SizeOverflow)?;
        let tiles = self.heads * self.queries.div_ceil(QUERY_TILE);
        let per_job = (tiles / 2).min(TILES_PER_JOB);
        let cost = scores
            .saturating_mul(self.depth.saturating_add(self.channels))
            .saturating_mul(per_job);
        if per_job == 0 || executor.parallelism(2, cost) < 2 {
            return Ok(Plan {
                tiles,
                per_job: 0,
                cost,
                scores,
                worker: scores,
                scratch: scores,
            });
        }
        let worker = self
            .channels
            .checked_mul(QUERY_TILE * per_job)
            .and_then(|n| scores.checked_add(n))
            .ok_or(Error::SizeOverflow)?;
        let scratch = worker.checked_mul(2).ok_or(Error::SizeOverflow)?;
        Ok(Plan {
            tiles,
            per_job,
            cost,
            scores,
            worker,
            scratch,
        })
    }

    /// Number of FP32 elements needed by run_scheduled. Serial execution needs
    /// keys × QUERY_TILE elements, exactly the same arena as run.
    pub fn scratch_elements(self, executor: &dyn PlaneExecutor) -> Result<usize, Error> {
        Ok(self.plan(executor)?.scratch)
    }

    pub fn run(
        self,
        qkv: [&[f32]; 3],
        out: &mut [f32],
        scratch: &mut [f32],
        scale: f32,
        mut checkpoint: impl FnMut(),
    ) -> Result<(), Error> {
        self.buffers(qkv, out)?;
        let required = self
            .keys
            .checked_mul(QUERY_TILE)
            .ok_or(Error::SizeOverflow)?;
        let tile = scratch
            .get_mut(..required)
            .ok_or(Error::ScratchTooSmall { required })?;
        let rows = tile.as_chunks_mut::<QUERY_TILE>().0;
        for (index, dst) in out
            .chunks_exact_mut(self.channels * self.queries)
            .enumerate()
        {
            let head = self.head(qkv, index);
            for col in (0..self.queries).step_by(QUERY_TILE) {
                checkpoint();
                head.tile(col, rows, scale, &mut dst[col..], self.queries);
            }
        }
        Ok(())
    }

    /// Evaluate independent query tiles concurrently. Workers own their score
    /// and result slots. After each join the caller scatters the results to CHW.
    /// Only the caller invokes checkpoint; workers neither allocate nor do I/O.
    pub fn run_scheduled(
        self,
        qkv: [&[f32]; 3],
        out: &mut [f32],
        scratch: &mut [f32],
        scale: f32,
        executor: &dyn PlaneExecutor,
        checkpoint: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        let p = self.plan(executor)?;
        if p.per_job == 0 {
            return self.run(qkv, out, scratch, scale, checkpoint);
        }
        self.buffers(qkv, out)?;
        let scratch = scratch.get_mut(..p.scratch).ok_or(Error::ScratchTooSmall {
            required: p.scratch,
        })?;
        let per_head = self.queries.div_ceil(QUERY_TILE);
        let output_tile = self.channels * QUERY_TILE;
        for base in (0..p.tiles).step_by(2 * p.per_job) {
            let count = (p.tiles - base).min(2 * p.per_job);
            let half = count.div_ceil(2);
            let work = &mut scratch[..count.min(2) * p.worker];
            executor.for_each(work, p.worker, p.cost, checkpoint, &|job, slot| {
                let start = job * half;
                let (scores, results) = slot.split_at_mut(p.scores);
                let rows = scores.as_chunks_mut::<QUERY_TILE>().0;
                for (i, dest) in results
                    .chunks_exact_mut(output_tile)
                    .take((count - start).min(half))
                    .enumerate()
                {
                    let tile = base + start + i;
                    let col = (tile % per_head) * QUERY_TILE;
                    self.head(qkv, tile / per_head)
                        .tile(col, rows, scale, dest, QUERY_TILE);
                }
            });
            for i in 0..count {
                let tile = base + i;
                let col = (tile % per_head) * QUERY_TILE;
                let n = (self.queries - col).min(QUERY_TILE);
                let src = (i / half) * p.worker + p.scores + (i % half) * output_tile;
                let dest = (tile / per_head) * self.channels * self.queries + col;
                for c in 0..self.channels {
                    out[dest + c * self.queries..][..n]
                        .copy_from_slice(&work[src + c * QUERY_TILE..][..n]);
                }
            }
        }
        Ok(())
    }
}
