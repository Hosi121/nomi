//! Single-sequence FP32 Llama decoder with a caller-sized KV cache.
//! Loads the little-endian llama2.c v0 checkpoint, including grouped-query attention.
use crate::{Error, silu};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub max_context: usize,
}

fn product(d: &[usize]) -> Result<usize, Error> {
    d.iter()
        .try_fold(1usize, |v, &n| v.checked_mul(n).ok_or(Error::SizeOverflow))
}

impl Config {
    pub(crate) fn validate(self) -> Result<(), Error> {
        if [
            self.dim,
            self.hidden,
            self.layers,
            self.heads,
            self.kv_heads,
            self.vocab,
            self.max_context,
        ]
        .contains(&0)
            || !self.dim.is_multiple_of(self.heads)
            || !self.heads.is_multiple_of(self.kv_heads)
            || !(self.dim / self.heads).is_multiple_of(2)
        {
            return Err(Error::InvalidShape);
        }
        Ok(())
    }
    fn head(self) -> usize {
        self.dim / self.heads
    }
    pub(crate) fn kv(self) -> usize {
        self.kv_heads * self.head()
    }
    pub fn kv_elements(self, context: usize) -> Result<usize, Error> {
        self.validate()?;
        if context == 0 || context > self.max_context {
            return Err(Error::InvalidShape);
        }
        product(&[2, self.layers, context, self.kv()])
    }
    /// Extra scratch for a layer-major prefill tile, in FP32 elements.
    pub fn batch_elements(self, batch: usize) -> Result<usize, Error> {
        self.validate()?;
        if batch == 0 || batch > self.max_context {
            return Err(Error::InvalidShape);
        }
        let per = product(&[4, self.dim])?
            .checked_add(product(&[2, self.hidden])?)
            .and_then(|v| v.checked_add(self.head()))
            .ok_or(Error::SizeOverflow)?;
        product(&[batch, per])
    }
    pub fn arena_elements(self, context: usize) -> Result<usize, Error> {
        let cache = self.kv_elements(context)?;
        [
            cache,
            product(&[4, self.dim])?,
            product(&[2, self.hidden])?,
            self.head(),
            context,
            self.vocab,
        ]
        .iter()
        .try_fold(0usize, |s, &v| s.checked_add(v).ok_or(Error::SizeOverflow))
    }
}

pub struct Llama<'a> {
    config: Config,
    embed: &'a [f32],
    att_norm: &'a [f32],
    wq: &'a [f32],
    wk: &'a [f32],
    wv: &'a [f32],
    wo: &'a [f32],
    ffn_norm: &'a [f32],
    gate: &'a [f32],
    down: &'a [f32],
    up: &'a [f32],
    final_norm: &'a [f32],
    head: &'a [f32],
}

impl<'a> Llama<'a> {
    pub fn load_v0(bytes: &'a [u8]) -> Result<Self, Error> {
        if !cfg!(target_endian = "little") {
            return Err(Error::InvalidModel);
        }
        let (header, data) = bytes.split_at_checked(28).ok_or(Error::InvalidModel)?;
        let mut dims = [0i32; 7];
        for (d, b) in dims.iter_mut().zip(header.chunks_exact(4)) {
            *d = i32::from_le_bytes(b.try_into().unwrap());
        }
        let [dim, hidden, layers, heads, kv_heads, vocab, max_context] = dims;
        let size = |v: i32| usize::try_from(v).map_err(|_| Error::InvalidShape);
        let c = Config {
            dim: size(dim)?,
            hidden: size(hidden)?,
            layers: size(layers)?,
            heads: size(heads)?,
            kv_heads: size(kv_heads)?,
            vocab: size(vocab.checked_abs().ok_or(Error::InvalidShape)?)?,
            max_context: size(max_context)?,
        };
        c.validate()?;
        let mut all = bytemuck::try_cast_slice(data).map_err(|_| Error::InvalidModel)?;
        let mut take = |shape: &[usize]| -> Result<&'a [f32], Error> {
            let (value, rest) = all.split_at_checked(product(shape)?).ok_or(Error::Length)?;
            all = rest;
            Ok(value)
        };
        let (d, h, l, k) = (c.dim, c.hidden, c.layers, c.kv());
        let embed = take(&[c.vocab, d])?;
        let att_norm = take(&[l, d])?;
        let wq = take(&[l, d, d])?;
        let wk = take(&[l, k, d])?;
        let wv = take(&[l, k, d])?;
        let wo = take(&[l, d, d])?;
        let ffn_norm = take(&[l, d])?;
        let gate = take(&[l, h, d])?;
        let down = take(&[l, d, h])?;
        let up = take(&[l, h, d])?;
        let final_norm = take(&[d])?;
        take(&[c.max_context, c.head()])?; // Legacy serialized RoPE tables.
        let head = if vocab > 0 {
            embed
        } else {
            take(&[c.vocab, d])?
        };
        if !all.is_empty() {
            return Err(Error::Length);
        }
        Ok(Self {
            config: c,
            embed,
            att_norm,
            wq,
            wk,
            wv,
            wo,
            ffn_norm,
            gate,
            down,
            up,
            final_norm,
            head,
        })
    }
    pub fn config(&self) -> Config {
        self.config
    }

    pub fn session<'m, 's>(
        &'m self,
        context: usize,
        arena: &'s mut [f32],
    ) -> Result<Session<'m, 'a, 's>, Error> {
        Decoder::new(self, context, arena)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tensor {
    Embedding,
    AttentionNorm(usize),
    Query(usize),
    Key(usize),
    Value(usize),
    AttentionOut(usize),
    FfnNorm(usize),
    Gate(usize),
    Up(usize),
    Down(usize),
    FinalNorm,
    Classifier,
}

/// Matrix rows and normalization weights can reside in mapped memory or external storage.
pub trait Weights {
    fn config(&self) -> Config;
    fn rope_theta(&self) -> f32;
    fn split_rope(&self) -> bool;
    fn embedding(&mut self, token: usize, out: &mut [f32]) -> Result<(), Error>;
    fn rms(&mut self, tensor: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error>;
    fn project(&mut self, tensor: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error>;
    fn project_many(
        &mut self,
        tensor: Tensor,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
    ) -> Result<(), Error> {
        if batch == 0
            || x.len() < batch
            || out.len() < batch
            || !x.len().is_multiple_of(batch)
            || !out.len().is_multiple_of(batch)
        {
            return Err(Error::InvalidShape);
        }
        let (nx, ny) = (x.len() / batch, out.len() / batch);
        for (a, b) in x.chunks_exact(nx).zip(out.chunks_exact_mut(ny)) {
            self.project(tensor, a, b)?;
        }
        Ok(())
    }
}

impl Weights for &Llama<'_> {
    fn config(&self) -> Config {
        self.config
    }
    fn rope_theta(&self) -> f32 {
        10000.
    }
    fn split_rope(&self) -> bool {
        false
    }
    fn embedding(&mut self, token: usize, out: &mut [f32]) -> Result<(), Error> {
        let d = self.config.dim;
        let start = token.checked_mul(d).ok_or(Error::SizeOverflow)?;
        let row = self
            .embed
            .get(start..)
            .and_then(|v| v.get(..d))
            .ok_or(Error::Length)?;
        if row.len() != out.len() {
            return Err(Error::Length);
        }
        out.copy_from_slice(row);
        Ok(())
    }
    fn rms(&mut self, tensor: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error> {
        let d = self.config.dim;
        let (weights, index) = match tensor {
            Tensor::AttentionNorm(l) => (self.att_norm, l),
            Tensor::FfnNorm(l) => (self.ffn_norm, l),
            Tensor::FinalNorm => (self.final_norm, 0),
            _ => return Err(Error::InvalidModel),
        };
        let offset = index.checked_mul(d).ok_or(Error::SizeOverflow)?;
        let w = weights
            .get(offset..)
            .and_then(|v| v.get(..d))
            .ok_or(Error::Length)?;
        if x.len() != d || out.len() != d {
            return Err(Error::Length);
        }
        norm(x, w, out);
        Ok(())
    }
    fn project(&mut self, tensor: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error> {
        let (weights, layer) = match tensor {
            Tensor::Query(l) => (self.wq, l),
            Tensor::Key(l) => (self.wk, l),
            Tensor::Value(l) => (self.wv, l),
            Tensor::AttentionOut(l) => (self.wo, l),
            Tensor::Gate(l) => (self.gate, l),
            Tensor::Up(l) => (self.up, l),
            Tensor::Down(l) => (self.down, l),
            Tensor::Classifier => (self.head, 0),
            _ => return Err(Error::InvalidModel),
        };
        if x.is_empty() || out.is_empty() {
            return Err(Error::InvalidShape);
        }
        let size = product(&[x.len(), out.len()])?;
        let offset = layer.checked_mul(size).ok_or(Error::SizeOverflow)?;
        let w = weights
            .get(offset..)
            .and_then(|v| v.get(..size))
            .ok_or(Error::Length)?;
        linear(w, x, out);
        Ok(())
    }
}

pub type Session<'m, 'a, 's> = Decoder<'s, &'m Llama<'a>>;
pub struct Decoder<'s, W> {
    model: W,
    position: usize,
    work: Work<'s>,
    history: History<'s>,
    logits: &'s mut [f32],
}

struct Work<'a> {
    x: &'a mut [f32],
    norm: &'a mut [f32],
    q: &'a mut [f32],
    context_vec: &'a mut [f32],
    gate: &'a mut [f32],
    up: &'a mut [f32],
    trig: &'a mut [f32],
}
impl<'a> Work<'a> {
    fn take(c: Config, batch: usize, arena: &'a mut [f32]) -> Result<(Self, &'a mut [f32]), Error> {
        let required = c.batch_elements(batch)?;
        if arena.len() < required {
            return Err(Error::ScratchTooSmall { required });
        }
        let (x, rest) = arena.split_at_mut(c.dim * batch);
        let (norm, rest) = rest.split_at_mut(x.len());
        let (q, rest) = rest.split_at_mut(x.len());
        let (context_vec, rest) = rest.split_at_mut(x.len());
        let (gate, rest) = rest.split_at_mut(c.hidden * batch);
        let (up, rest) = rest.split_at_mut(gate.len());
        let (trig, rest) = rest.split_at_mut(c.head() * batch);
        Ok((
            Self {
                x,
                norm,
                q,
                context_vec,
                gate,
                up,
                trig,
            },
            rest,
        ))
    }
}
struct History<'a> {
    capacity: usize,
    keys: &'a mut [f32],
    values: &'a mut [f32],
    scores: &'a mut [f32],
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0., |sum, (&a, &b)| sum + a * b)
}
fn linear(w: &[f32], x: &[f32], out: &mut [f32]) {
    for (v, row) in out.iter_mut().zip(w.chunks_exact(x.len())) {
        *v = dot(row, x);
    }
}
fn norm(x: &[f32], weights: &[f32], out: &mut [f32]) {
    let rs = 1. / libm::sqrtf(dot(x, x) / x.len() as f32 + 1e-5);
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(weights) {
        *o = w * (rs * v);
    }
}
fn rope(v: &mut [f32], trig: &[f32], split: bool) {
    for head in v.chunks_exact_mut(trig.len()) {
        for (i, cs) in trig.chunks_exact(2).enumerate() {
            let (lo, hi) = if split {
                (i, i + trig.len() / 2)
            } else {
                (2 * i, 2 * i + 1)
            };
            let (a, b) = (head[lo], head[hi]);
            head[lo] = a * cs[0] - b * cs[1];
            head[hi] = a * cs[1] + b * cs[0];
        }
    }
}
fn add(x: &mut [f32], v: &[f32]) {
    for (x, &v) in x.iter_mut().zip(v) {
        *x += v;
    }
}

impl<'s, W: Weights> Decoder<'s, W> {
    pub fn new(model: W, context: usize, arena: &'s mut [f32]) -> Result<Self, Error> {
        let c = model.config();
        let required = c.arena_elements(context)?;
        if arena.len() < required {
            return Err(Error::ScratchTooSmall { required });
        }
        let (work, rest) = Work::take(c, 1, arena)?;
        let (scores, rest) = rest.split_at_mut(context);
        let (logits, rest) = rest.split_at_mut(c.vocab);
        let cache = c.kv_elements(context)? / 2;
        let (keys, rest) = rest.split_at_mut(cache);
        let values = &mut rest[..cache];
        Ok(Self {
            model,
            position: 0,
            work,
            history: History {
                capacity: context,
                keys,
                values,
                scores,
            },
            logits,
        })
    }

    pub fn position(&self) -> usize {
        self.position
    }
    pub fn reset(&mut self) {
        self.position = 0;
    }
    pub fn step(&mut self, token: u32) -> Result<&[f32], Error> {
        self.prefill(core::slice::from_ref(&token))
    }

    /// Consume a prompt in order. Only the last token requires a vocabulary projection.
    /// Validation precedes all state changes, including when the context is full.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32], Error> {
        self.prefill_inner(tokens, None)
    }

    /// Sweep each layer's matrices once per tile of prompt tokens. A short
    /// scratch slice is rejected before changing the KV cursor.
    pub fn prefill_batched(
        &mut self,
        tokens: &[u32],
        batch: usize,
        scratch: &mut [f32],
    ) -> Result<&[f32], Error> {
        if batch == 0 {
            return Err(Error::InvalidShape);
        }
        if batch == 1 {
            return self.prefill(tokens);
        }
        self.prefill_inner(tokens, Some((batch, scratch)))
    }

    fn prefill_inner(
        &mut self,
        tokens: &[u32],
        mut batching: Option<(usize, &mut [f32])>,
    ) -> Result<&[f32], Error> {
        let c = self.model.config();
        if tokens.is_empty() || tokens.iter().any(|&v| v as usize >= c.vocab) {
            return Err(Error::InvalidShape);
        }
        if tokens.len() > self.history.capacity - self.position {
            return Err(Error::ContextFull);
        }
        let batch = batching.as_ref().map_or(1, |(b, _)| (*b).min(tokens.len()));
        // Only new cache rows are written. Restoring the cursor makes a failed
        // file read retryable even after several successful tiles.
        let initial = self.position;
        let result = (|| {
            for tile in tokens.chunks(batch) {
                if tile.len() == 1 {
                    self.history
                        .block(&mut self.model, &mut self.work, tile, self.position)?;
                } else {
                    let scratch = &mut *batching.as_mut().ok_or(Error::InvalidShape)?.1;
                    let (mut work, _) = Work::take(c, tile.len(), scratch)?;
                    self.history
                        .block(&mut self.model, &mut work, tile, self.position)?;
                    self.work
                        .x
                        .copy_from_slice(&work.x[(tile.len() - 1) * c.dim..]);
                }
                self.position += tile.len();
            }
            self.model
                .rms(Tensor::FinalNorm, self.work.x, self.work.norm)?;
            self.model
                .project(Tensor::Classifier, self.work.norm, self.logits)
        })();
        if let Err(e) = result {
            self.position = initial;
            return Err(e);
        }
        Ok(self.logits)
    }
}

impl History<'_> {
    fn block(
        &mut self,
        model: &mut impl Weights,
        w: &mut Work<'_>,
        tokens: &[u32],
        start: usize,
    ) -> Result<(), Error> {
        let c = model.config();
        let (kv, head, batch) = (c.kv(), c.head(), tokens.len());
        let limit = start + batch;
        for (j, (&token, (x, trig))) in tokens
            .iter()
            .zip(
                w.x.chunks_exact_mut(c.dim)
                    .zip(w.trig.chunks_exact_mut(head)),
            )
            .enumerate()
        {
            model.embedding(token as usize, x)?;
            for (i, cs) in trig.chunks_exact_mut(2).enumerate() {
                let angle = (start + j) as f32
                    / libm::powf(model.rope_theta(), (2 * i) as f32 / head as f32);
                (cs[0], cs[1]) = (libm::cosf(angle), libm::sinf(angle));
            }
        }
        for l in 0..c.layers {
            for (x, n) in w.x.chunks_exact(c.dim).zip(w.norm.chunks_exact_mut(c.dim)) {
                model.rms(Tensor::AttentionNorm(l), x, n)?;
            }
            model.project_many(Tensor::Query(l), w.norm, w.q, batch)?;
            let base = l * self.capacity * kv;
            let keys = &mut self.keys[base..base + limit * kv];
            let values = &mut self.values[base..base + limit * kv];
            model.project_many(Tensor::Key(l), w.norm, &mut keys[start * kv..], batch)?;
            model.project_many(Tensor::Value(l), w.norm, &mut values[start * kv..], batch)?;
            for (j, ((q, context_vec), trig)) in
                w.q.chunks_exact_mut(c.dim)
                    .zip(w.context_vec.chunks_exact_mut(c.dim))
                    .zip(w.trig.chunks_exact(head))
                    .enumerate()
            {
                let t = start + j;
                rope(q, trig, model.split_rope());
                rope(&mut keys[t * kv..(t + 1) * kv], trig, model.split_rope());
                attention(
                    c,
                    q,
                    context_vec,
                    &keys[..(t + 1) * kv],
                    &values[..(t + 1) * kv],
                    &mut self.scores[..=t],
                );
            }
            model.project_many(Tensor::AttentionOut(l), w.context_vec, w.norm, batch)?;
            add(w.x, w.norm);
            for (x, n) in w.x.chunks_exact(c.dim).zip(w.norm.chunks_exact_mut(c.dim)) {
                model.rms(Tensor::FfnNorm(l), x, n)?;
            }
            model.project_many(Tensor::Gate(l), w.norm, w.gate, batch)?;
            model.project_many(Tensor::Up(l), w.norm, w.up, batch)?;
            for (g, &u) in w.gate.iter_mut().zip(w.up.iter()) {
                *g = silu(*g) * u;
            }
            model.project_many(Tensor::Down(l), w.gate, w.norm, batch)?;
            add(w.x, w.norm);
        }
        Ok(())
    }
}

fn attention(
    c: Config,
    queries: &[f32],
    context_vec: &mut [f32],
    keys: &[f32],
    values: &[f32],
    scores: &mut [f32],
) {
    let (kv, head) = (c.kv(), c.head());
    for (i, (q, weighted)) in queries
        .chunks_exact(head)
        .zip(context_vec.chunks_exact_mut(head))
        .enumerate()
    {
        let offset = i / (c.heads / c.kv_heads) * head;
        let mut max = f32::NEG_INFINITY;
        for (score, k) in scores.iter_mut().zip(keys.chunks_exact(kv)) {
            *score = dot(q, &k[offset..][..head]) / libm::sqrtf(head as f32);
            max = max.max(*score);
        }
        let mut sum = 0.;
        for s in &mut *scores {
            *s = libm::expf(*s - max);
            sum += *s;
        }
        weighted.fill(0.);
        for (&s, v) in scores.iter().zip(values.chunks_exact(kv)) {
            let a = s / sum;
            for (o, &v) in weighted.iter_mut().zip(&v[offset..][..head]) {
                *o += a * v;
            }
        }
    }
}
