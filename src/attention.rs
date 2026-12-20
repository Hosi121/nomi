//! Exact unmasked FP32 attention for channel-major tensors.
//! Each matrix multiply follows the original reduction order.
mod projected;

pub use projected::ProjectedHead;
#[cfg(feature = "attention-probe")]
pub use projected::probe::{AttentionPlan, ScoreOrder};
pub(crate) use projected::{normalize_scores, softmax_exp};

use crate::{Error, conv::PlaneExecutor};

pub const QUERY_TILE: usize = 4;
// Each worker reuses one score tile for up to four consecutive query tiles
// before joining. Thus a synchronization never requires all logits or outputs.
const TILES_PER_JOB: usize = 4;
// A worker can keep this many score rows in 256 bytes on its stack.
const SHORT_KEYS: usize = 16;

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
        // Reuse each score load for two consecutive depth terms. Each
        // lane still accumulates in depth order, including an odd tail.
        let query = |row: &[f32]| {
            let mut q = [0.; QUERY_TILE];
            q[..n].copy_from_slice(&row[first..first + n]);
            q
        };
        let mut planes = self
            .q
            .chunks_exact(self.queries)
            .zip(self.k.chunks_exact(self.keys));
        while let Some((q0, k0)) = planes.next() {
            let a = query(q0);
            if let Some((q1, k1)) = planes.next() {
                let b = query(q1);
                for ((scores, &u), &v) in rows.iter_mut().zip(k0).zip(k1) {
                    for lane in 0..QUERY_TILE {
                        scores[lane] += a[lane] * u;
                        scores[lane] += b[lane] * v;
                    }
                }
            } else {
                for (scores, &u) in rows.iter_mut().zip(k0) {
                    for lane in 0..QUERY_TILE {
                        scores[lane] += a[lane] * u;
                    }
                }
            }
        }
        #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
        projected::normalize_columns::<QUERY_TILE>(rows.as_flattened_mut(), self.keys, n, scale);
        #[cfg(not(all(feature = "esp32s3-fp", target_arch = "xtensa")))]
        normalize(rows, scale);

        // Each pair of output channels shares one pass over the probabilities.
        let mut channels = self
            .v
            .chunks_exact(self.keys)
            .zip(output.chunks_mut(stride));
        while let Some((v0, d0)) = channels.next() {
            let mut a = [0.; QUERY_TILE];
            if let Some((v1, d1)) = channels.next() {
                let mut b = [0.; QUERY_TILE];
                for ((&x, &y), scores) in v0.iter().zip(v1).zip(&*rows) {
                    for lane in 0..QUERY_TILE {
                        a[lane] += x * scores[lane];
                        b[lane] += y * scores[lane];
                    }
                }
                d1[..n].copy_from_slice(&b[..n]);
            } else {
                for (&x, scores) in v0.iter().zip(&*rows) {
                    for lane in 0..QUERY_TILE {
                        a[lane] += x * scores[lane];
                    }
                }
            }
            d0[..n].copy_from_slice(&a[..n]);
        }
    }
}

#[cfg(not(all(feature = "esp32s3-fp", target_arch = "xtensa")))]
fn normalize<const LANES: usize>(rows: &mut [[f32; LANES]], scale: f32) {
    let mut maxima = [f32::NEG_INFINITY; LANES];
    for scores in &mut *rows {
        for lane in 0..LANES {
            scores[lane] *= scale;
            maxima[lane] = maxima[lane].max(scores[lane]);
        }
    }
    let mut sums = [0.; LANES];
    for scores in &mut *rows {
        for lane in 0..LANES {
            let x = scores[lane] - maxima[lane];
            scores[lane] = if cfg!(all(feature = "esp32p4-fp", target_arch = "riscv32")) {
                projected::softmax_exp(x)
            } else {
                libm::expf(x)
            };
            sums[lane] += scores[lane];
        }
    }
    for scores in &mut *rows {
        for lane in 0..LANES {
            scores[lane] /= sums[lane];
        }
    }
}

/// Normalize one query against a channel-major key matrix. Each output
/// element is the probability of one key. This split lets an SD reader
/// fetch values while the other core computes the probabilities.
pub fn query_weights(
    query: &[f32],
    keys: &[f32],
    scores: &mut [f32],
    scale: f32,
) -> Result<(), Error> {
    if query.is_empty() || scores.is_empty() {
        return Err(Error::InvalidShape);
    }
    if query.len().checked_mul(scores.len()) != Some(keys.len()) {
        return Err(Error::Length);
    }
    score_query(query, keys, scores, scale);
    Ok(())
}

fn score_query(query: &[f32], keys: &[f32], scores: &mut [f32], scale: f32) {
    scores.fill(0.);
    // The projection has a single output channel. Attention always rounds
    // the product before the addition, even in a fused convolution build.
    if crate::conv::POINTWISE_FMA {
        for (&q, plane) in query.iter().zip(keys.chunks_exact(scores.len())) {
            for (s, &k) in scores.iter_mut().zip(plane) {
                *s += q * k;
            }
        }
    } else {
        crate::conv::add_pointwise(scores, query, keys);
    }
    normalize_query(scores, scale);
}

fn normalize_query(scores: &mut [f32], scale: f32) {
    #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
    projected::normalize_columns::<1>(scores, scores.len(), 1, scale);
    #[cfg(not(all(feature = "esp32s3-fp", target_arch = "xtensa")))]
    normalize(scores.as_chunks_mut::<1>().0, scale);
}

/// Compute the output channels of a single query. Values are laid out as
/// `[channels, keys]`. The reader can refill K as soon as [`query_weights`] ends.
pub fn mix_values(weights: &[f32], values: &[f32], output: &mut [f32]) -> Result<(), Error> {
    if weights.is_empty() || output.is_empty() {
        return Err(Error::InvalidShape);
    }
    if weights.len().checked_mul(output.len()) != Some(values.len()) {
        return Err(Error::Length);
    }
    mix_query(weights, values, output);
    Ok(())
}

fn mix_query(weights: &[f32], values: &[f32], output: &mut [f32]) {
    let keys = weights.len();
    let (rows, tail) = output.as_chunks_mut::<4>();
    let start = rows.len() * 4 * keys;
    for (out, group) in rows.iter_mut().zip(values.chunks_exact(4 * keys)) {
        let mut sum = [0.; 4];
        for (i, &weight) in weights.iter().enumerate() {
            for c in 0..4 {
                sum[c] += group[c * keys + i] * weight;
            }
        }
        *out = sum;
    }
    for (y, row) in tail.iter_mut().zip(values[start..].chunks_exact(keys)) {
        *y = row
            .iter()
            .zip(weights)
            .fold(0., |sum, (&x, &w)| sum + x * w);
    }
}

enum Plan {
    Serial { scores: usize },
    Heads { cost: usize },
    Tiles(Tiles),
}

struct Tiles {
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
        // Tiling a short key sequence can leave each work item below
        // the parallel dispatch threshold. Give workers complete heads
        // instead, so they write directly to independent output planes.
        if self.keys <= SHORT_KEYS && self.heads.is_multiple_of(2) {
            let cost = self
                .queries
                .saturating_mul(self.keys)
                .saturating_mul(self.depth.saturating_add(self.channels));
            if cost <= 1 << 20 && executor.parallelism(self.heads, cost) >= 2 {
                return Ok(Plan::Heads { cost });
            }
        }
        let width = if self.queries == 1 { 1 } else { QUERY_TILE };
        let tiles = self.heads * self.queries.div_ceil(QUERY_TILE);
        let per_job = (tiles / 2).min(TILES_PER_JOB);
        let cost = self
            .keys
            .saturating_mul(width)
            .saturating_mul(self.depth.saturating_add(self.channels))
            .saturating_mul(per_job);
        let serial = per_job == 0 || executor.parallelism(2, cost) < 2;
        let scores = self.keys.checked_mul(width).ok_or(Error::SizeOverflow)?;
        if serial {
            return Ok(Plan::Serial { scores });
        }
        let worker = self
            .channels
            .checked_mul(width * per_job)
            .and_then(|n| scores.checked_add(n))
            .ok_or(Error::SizeOverflow)?;
        let scratch = worker.checked_mul(2).ok_or(Error::SizeOverflow)?;
        Ok(Plan::Tiles(Tiles {
            tiles,
            per_job,
            cost,
            scores,
            worker,
            scratch,
        }))
    }

    /// Number of FP32 elements needed by run_scheduled. Each score tile holds
    /// one score per key for a single query and QUERY_TILE per key otherwise. The
    /// short-key head schedule uses 256 stack bytes per worker and no arena.
    pub fn scratch_elements(self, executor: &dyn PlaneExecutor) -> Result<usize, Error> {
        Ok(match self.plan(executor)? {
            Plan::Serial { scores } => scores,
            Plan::Heads { .. } => 0,
            Plan::Tiles(p) => p.scratch,
        })
    }

    /// Attend to a token-major K/V history without transposing a head.
    /// Each history row holds all key heads followed by all value heads.
    /// Query and output rows are token-major too, with heads contiguous.
    ///
    /// The queries correspond to the last `queries` positions of the
    /// history. Each one sees only the rows up to its own position. Pass
    /// at least `queries * heads * keys` floats of scratch space.
    pub fn run_cached(
        self,
        queries: &[f32],
        history: &[f32],
        output: &mut [f32],
        scratch: &mut [f32],
        scale: f32,
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        self.validate()?;
        if self.queries > self.keys {
            return Err(Error::InvalidShape);
        }
        let key_width = self.heads * self.depth;
        let width = key_width
            .checked_add(self.heads * self.channels)
            .ok_or(Error::SizeOverflow)?;
        if history.len() != width.checked_mul(self.keys).ok_or(Error::SizeOverflow)?
            || queries.len() != self.size(self.depth, self.queries)?
            || output.len() != self.size(self.channels, self.queries)?
        {
            return Err(Error::Length);
        }
        let required = self.size(self.queries, self.keys)?;
        let scores = scratch
            .get_mut(..required)
            .ok_or(Error::ScratchTooSmall { required })?;
        let visible = |i: usize| self.keys - self.queries + i / self.heads + 1;
        executor.for_each(
            scores,
            self.keys,
            self.keys * self.depth,
            &mut || {},
            &|i, weights| {
                let query = &queries[i * self.depth..][..self.depth];
                let start = (i % self.heads) * self.depth;
                let weights = &mut weights[..visible(i)];
                for (score, row) in weights.iter_mut().zip(history.chunks_exact(width)) {
                    *score = row[start..][..self.depth]
                        .iter()
                        .zip(query)
                        .fold(0., |sum, (&k, &q)| sum + q * k);
                }
                normalize_query(weights, scale);
            },
        );
        executor.for_each(
            output,
            self.channels,
            self.keys * self.channels,
            &mut || {},
            &|i, dst| {
                let start = key_width + (i % self.heads) * self.channels;
                let weights = &scores[i * self.keys..][..visible(i)];
                dst.fill(0.);
                for (&weight, row) in weights.iter().zip(history.chunks_exact(width)) {
                    for (value, &v) in dst.iter_mut().zip(&row[start..][..self.channels]) {
                        *value += v * weight;
                    }
                }
            },
        );
        Ok(())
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
        if self.queries == 1 {
            let scores = scratch.get_mut(..self.keys).ok_or(Error::ScratchTooSmall {
                required: self.keys,
            })?;
            for (h, dst) in out.chunks_exact_mut(self.channels).enumerate() {
                checkpoint();
                let head = self.head(qkv, h);
                score_query(head.q, head.k, scores, scale);
                mix_query(scores, head.v, dst);
            }
            return Ok(());
        }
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

    /// Evaluate independent heads or query tiles concurrently. Tile workers
    /// own result slots that the caller scatters to CHW after joining.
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
        let p = match self.plan(executor)? {
            Plan::Serial { .. } => return self.run(qkv, out, scratch, scale, checkpoint),
            Plan::Heads { cost } => {
                self.buffers(qkv, out)?;
                let span = self.channels * self.queries;
                executor.for_each(out, span, cost, checkpoint, &|i, dst| {
                    let mut rows = [[0.; QUERY_TILE]; SHORT_KEYS];
                    let head = self.head(qkv, i);
                    for col in (0..self.queries).step_by(QUERY_TILE) {
                        head.tile(
                            col,
                            &mut rows[..self.keys],
                            scale,
                            &mut dst[col..],
                            self.queries,
                        );
                    }
                });
                return Ok(());
            }
            Plan::Tiles(p) => p,
        };
        self.buffers(qkv, out)?;
        let scratch = scratch.get_mut(..p.scratch).ok_or(Error::ScratchTooSmall {
            required: p.scratch,
        })?;
        let per_head = self.queries.div_ceil(QUERY_TILE);
        let width = if self.queries == 1 { 1 } else { QUERY_TILE };
        let output_tile = self.channels * width;
        for base in (0..p.tiles).step_by(2 * p.per_job) {
            let count = (p.tiles - base).min(2 * p.per_job);
            let half = count.div_ceil(2);
            let work = &mut scratch[..count.min(2) * p.worker];
            executor.for_each(work, p.worker, p.cost, checkpoint, &|job, slot| {
                let start = job * half;
                let (scores, results) = slot.split_at_mut(p.scores);
                for (i, dest) in results
                    .chunks_exact_mut(output_tile)
                    .take((count - start).min(half))
                    .enumerate()
                {
                    let tile = base + start + i;
                    let col = (tile % per_head) * QUERY_TILE;
                    let head = self.head(qkv, tile / per_head);
                    if self.queries == 1 {
                        // Buffers and scratch were checked before dispatch.
                        score_query(head.q, head.k, scores, scale);
                        mix_query(scores, head.v, dest);
                    } else {
                        let rows = scores.as_chunks_mut::<QUERY_TILE>().0;
                        head.tile(col, rows, scale, dest, QUERY_TILE);
                    }
                }
            });
            for i in 0..count {
                let tile = base + i;
                let col = (tile % per_head) * QUERY_TILE;
                let n = (self.queries - col).min(QUERY_TILE);
                let src = (i / half) * p.worker + p.scores + (i % half) * output_tile;
                let dest = (tile / per_head) * self.channels * self.queries + col;
                if self.queries == 1 {
                    out[dest..][..self.channels].copy_from_slice(&work[src..][..self.channels]);
                    continue;
                }
                for c in 0..self.channels {
                    out[dest + c * self.queries..][..n]
                        .copy_from_slice(&work[src + c * QUERY_TILE..][..n]);
                }
            }
        }
        Ok(())
    }
}
