//! FP32 Llama decoder with a caller-sized FP32 or BF16 KV cache.
//! Loads the little-endian llama2.c v0 checkpoint, including grouped-query attention.
use crate::{Error, silu};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    F32,
    Bf16,
}

impl KvPrecision {
    fn words(self, elements: usize) -> usize {
        match self {
            Self::F32 => elements,
            Self::Bf16 => elements.div_ceil(2),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// Use the full tile length here. GQA score rows are shared across tokens.
    pub fn batch_elements(self, batch: usize) -> Result<usize, Error> {
        self.validate()?;
        if batch == 0 || batch > self.max_context {
            return Err(Error::InvalidShape);
        }
        // Q and context die before gate and up are projected. During GQA
        // the spare part of each projection holds one additional score row.
        // Retain the same grouped path for every prefix that fitted before.
        let dim = product(&[batch, self.dim])?;
        let hidden = product(&[batch, self.hidden])?;
        let group = self.heads / self.kv_heads;
        let scores = if group.is_multiple_of(2) || group.is_multiple_of(3) {
            self.max_context.min(hidden)
        } else {
            0
        };
        let width = hidden.max(dim.checked_add(scores).ok_or(Error::SizeOverflow)?);
        let trig = product(&[batch, self.head()])?;
        dim.checked_add(width)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(trig))
            .ok_or(Error::SizeOverflow)
    }
    pub fn arena_elements(self, context: usize) -> Result<usize, Error> {
        self.arena_elements_with_kv(context, KvPrecision::F32)
    }
    /// Total workspace in aligned 32-bit words, including cache storage.
    pub fn arena_elements_with_kv(
        self,
        context: usize,
        precision: KvPrecision,
    ) -> Result<usize, Error> {
        self.workspace(context, precision, self.vocab)
    }
    /// Total 32-bit words when logits are visited in bounded vocabulary slices.
    pub fn workspace(
        self,
        context: usize,
        precision: KvPrecision,
        logit_rows: usize,
    ) -> Result<usize, Error> {
        if logit_rows == 0 || logit_rows > self.vocab {
            return Err(Error::InvalidShape);
        }
        let cache = precision.words(self.kv_elements(context)?);
        [cache, self.batch_elements(1)?, context, logit_rows]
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

    pub fn tied(&self) -> bool {
        core::ptr::eq(self.embed, self.head)
    }

    /// Borrow one contiguous tensor directly from the validated v0 mapping.
    pub fn tensor(&self, t: Tensor) -> Result<&'a [f32], Error> {
        let (bank, l) = match t {
            Tensor::Embedding => return Ok(self.embed),
            Tensor::Classifier => return Ok(self.head),
            Tensor::FinalNorm => return Ok(self.final_norm),
            Tensor::AttentionNorm(l) => (self.att_norm, l),
            Tensor::Query(l) => (self.wq, l),
            Tensor::Key(l) => (self.wk, l),
            Tensor::Value(l) => (self.wv, l),
            Tensor::AttentionOut(l) => (self.wo, l),
            Tensor::FfnNorm(l) => (self.ffn_norm, l),
            Tensor::Gate(l) => (self.gate, l),
            Tensor::Up(l) => (self.up, l),
            Tensor::Down(l) => (self.down, l),
        };
        bank.chunks_exact(bank.len() / self.config.layers)
            .nth(l)
            .ok_or(Error::Length)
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
    /// Normalize complete token rows using the same scale vector.
    /// Streaming readers can fetch that vector once per prompt tile.
    fn rms_many(&mut self, tensor: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error> {
        let dim = self.config().dim;
        if dim == 0 || x.is_empty() || x.len() != out.len() || !x.len().is_multiple_of(dim) {
            return Err(Error::InvalidShape);
        }
        for (row, dest) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            self.rms(tensor, row, dest)?;
        }
        Ok(())
    }
    fn project(&mut self, tensor: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error>;
    fn classifier_rows(&mut self, x: &[f32], first: usize, out: &mut [f32]) -> Result<(), Error> {
        if first != 0 || out.len() != self.config().vocab {
            return Err(Error::InvalidShape);
        }
        self.project(Tensor::Classifier, x, out)
    }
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
        if !matches!(
            tensor,
            Tensor::AttentionNorm(_) | Tensor::FfnNorm(_) | Tensor::FinalNorm
        ) {
            return Err(Error::InvalidModel);
        }
        let w = self.tensor(tensor)?;
        if x.len() != d || out.len() != d {
            return Err(Error::Length);
        }
        norm(x, w, out);
        Ok(())
    }
    fn classifier_rows(&mut self, x: &[f32], first: usize, out: &mut [f32]) -> Result<(), Error> {
        let d = self.config.dim;
        if d != x.len()
            || out.is_empty()
            || first > self.config.vocab
            || out.len() > self.config.vocab - first
        {
            return Err(Error::Length);
        }
        linear(&self.head[first * d..(first + out.len()) * d], x, out);
        Ok(())
    }
    fn project(&mut self, tensor: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error> {
        if matches!(
            tensor,
            Tensor::AttentionNorm(_) | Tensor::FfnNorm(_) | Tensor::FinalNorm | Tensor::Embedding
        ) {
            return Err(Error::InvalidModel);
        }
        let w = self.tensor(tensor)?;
        if x.is_empty() || out.is_empty() || x.len().checked_mul(out.len()) != Some(w.len()) {
            return Err(Error::Length);
        }
        linear(w, x, out);
        Ok(())
    }
}

pub type Session<'m, 'a, 's> = Decoder<'s, &'m Llama<'a>>;
/// The first `consumed` input IDs now have committed KV rows.
/// `next` is the verified greedy successor, still to be consumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedPrefix {
    pub consumed: usize,
    pub next: u32,
}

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
    q_gate: &'a mut [f32],
    context_up: &'a mut [f32],
    trig: &'a mut [f32],
}
impl<'a> Work<'a> {
    fn take(c: Config, batch: usize, arena: &'a mut [f32]) -> Result<(Self, &'a mut [f32]), Error> {
        let required = c.batch_elements(batch)?;
        if arena.len() < required {
            return Err(Error::ScratchTooSmall { required });
        }
        let (tile, rest) = arena.split_at_mut(required);
        let (x, tile) = tile.split_at_mut(c.dim * batch);
        let (norm, tile) = tile.split_at_mut(x.len());
        let (trig, tile) = tile.split_at_mut(c.head() * batch);
        let (q_gate, context_up) = tile.split_at_mut(tile.len() / 2);
        Ok((
            Self {
                x,
                norm,
                q_gate,
                context_up,
                trig,
            },
            rest,
        ))
    }
}
struct History<'a> {
    capacity: usize,
    cache: Cache<'a>,
    scores: &'a mut [f32],
}

enum Cache<'a> {
    F32 {
        keys: &'a mut [f32],
        values: &'a mut [f32],
    },
    Bf16 {
        keys: &'a mut [u16],
        values: &'a mut [u16],
    },
}

fn compact(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        ((b >> 16) as u16) | 0x40
    } else {
        (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
}

trait CacheValue: Copy {
    fn expand(self) -> f32;
}
impl CacheValue for f32 {
    #[inline]
    fn expand(self) -> f32 {
        self
    }
}
impl CacheValue for u16 {
    #[inline]
    fn expand(self) -> f32 {
        f32::from_bits(u32::from(self) << 16)
    }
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
        Self::with_kv(model, context, arena, KvPrecision::F32)
    }

    pub fn with_kv(
        model: W,
        context: usize,
        arena: &'s mut [f32],
        precision: KvPrecision,
    ) -> Result<Self, Error> {
        let vocab = model.config().vocab;
        Self::with_logit_rows(model, context, arena, precision, vocab)
    }

    pub fn with_logit_rows(
        model: W,
        context: usize,
        arena: &'s mut [f32],
        precision: KvPrecision,
        logit_rows: usize,
    ) -> Result<Self, Error> {
        let c = model.config();
        let required = c.workspace(context, precision, logit_rows)?;
        if arena.len() < required {
            return Err(Error::ScratchTooSmall { required });
        }
        let (work, rest) = Work::take(c, 1, arena)?;
        let (scores, rest) = rest.split_at_mut(context);
        let (logits, rest) = rest.split_at_mut(logit_rows);
        let n = c.kv_elements(context)?;
        let storage = &mut rest[..precision.words(n)];
        let cache = match precision {
            KvPrecision::F32 => {
                let (keys, values) = storage.split_at_mut(n / 2);
                Cache::F32 { keys, values }
            }
            KvPrecision::Bf16 => {
                let packed = bytemuck::cast_slice_mut::<f32, u16>(storage);
                let (keys, values) = packed[..n].split_at_mut(n / 2);
                Cache::Bf16 { keys, values }
            }
        };
        Ok(Self {
            model,
            position: 0,
            work,
            history: History {
                capacity: context,
                cache,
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
        self.prefill_batched(tokens, 1, &mut [])
    }

    /// Sweep each layer's matrices once per tile of prompt tokens. A short
    /// scratch slice is rejected before changing the KV cursor.
    pub fn prefill_batched(
        &mut self,
        tokens: &[u32],
        batch: usize,
        scratch: &mut [f32],
    ) -> Result<&[f32], Error> {
        let vocab = self.model.config().vocab;
        if self.logits.len() < vocab {
            return Err(Error::ScratchTooSmall { required: vocab });
        }
        self.visit_logits(tokens, batch, scratch, |_, _| Ok(()))?;
        Ok(self.logits)
    }

    /// Run the prompt, then visit contiguous rows of the last token's full
    /// vocabulary projection. Each slice is borrowed only during its callback.
    /// On failure the KV cursor is restored; discard already visited slices.
    pub fn visit_logits(
        &mut self,
        tokens: &[u32],
        batch: usize,
        scratch: &mut [f32],
        visit: impl FnMut(usize, &[f32]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.visit_logits_with_embeddings(tokens, batch, scratch, |_| None, visit)
    }

    /// Prefill with optional external embedding rows (e.g. projected image patches).
    /// `embedding` receives the absolute context position. Returning `None` uses
    /// that token's ordinary vocabulary embedding. A supplied row must have
    /// exactly `config.dim` elements. Errors restore the original KV cursor.
    pub fn visit_logits_with_embeddings<'e>(
        &mut self,
        tokens: &[u32],
        batch: usize,
        scratch: &mut [f32],
        embedding: impl Fn(usize) -> Option<&'e [f32]>,
        visit: impl FnMut(usize, &[f32]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if batch == 0 {
            return Err(Error::InvalidShape);
        }
        let mut batching = (batch > 1).then_some((batch, scratch));
        let c = self.model.config();
        self.validate_tokens(tokens)?;
        let batch = batching.as_ref().map_or(1, |(b, _)| (*b).min(tokens.len()));
        // Only new cache rows are written. Restoring the cursor makes a failed
        // file read retryable even after several successful tiles.
        let initial = self.position;
        let result = (|| {
            for tile in tokens.chunks(batch) {
                if tile.len() == 1 {
                    self.history.block(
                        &mut self.model,
                        &mut self.work,
                        tile,
                        self.position,
                        &embedding,
                    )?;
                } else {
                    let scratch = &mut *batching.as_mut().ok_or(Error::InvalidShape)?.1;
                    let (mut work, _) = Work::take(c, tile.len(), scratch)?;
                    self.history.block(
                        &mut self.model,
                        &mut work,
                        tile,
                        self.position,
                        &embedding,
                    )?;
                    self.work
                        .x
                        .copy_from_slice(&work.x[(tile.len() - 1) * c.dim..]);
                }
                self.position += tile.len();
            }
            visit_classifier(
                &mut self.model,
                self.work.x,
                self.work.norm,
                self.logits,
                visit,
            )
        })();
        if let Err(e) = result {
            self.position = initial;
            return Err(e);
        }
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), Error> {
        let vocab = self.model.config().vocab;
        if tokens.is_empty() || tokens.iter().any(|&v| v as usize >= vocab) {
            return Err(Error::InvalidShape);
        }
        if tokens.len() > self.history.capacity - self.position {
            return Err(Error::ContextFull);
        }
        Ok(())
    }

    /// Consume a known token followed by tentative successors in one causal tile.
    /// Stop at the first incorrect guess and return the actual next token, or a
    /// bonus token when all guesses match. A failed read leaves the cursor at
    /// its original position. Only the committed prefix is visible on retry.
    /// A multi-token tile uses `Config::batch_elements(tokens.len())` scratch.
    pub fn verify_greedy(
        &mut self,
        tokens: &[u32],
        scratch: &mut [f32],
    ) -> Result<VerifiedPrefix, Error> {
        self.validate_tokens(tokens)?;
        let c = self.model.config();
        let mut verify = |work: &mut Work<'_>| {
            self.history
                .block(&mut self.model, work, tokens, self.position, &|_| None)?;
            verify_successors(&mut self.model, work, self.logits, tokens)
        };
        let prefix = if tokens.len() == 1 {
            verify(&mut self.work)?
        } else {
            let (mut work, _) = Work::take(c, tokens.len(), scratch)?;
            verify(&mut work)?
        };
        self.position += prefix.consumed;
        Ok(prefix)
    }
}

fn verify_successors(
    model: &mut impl Weights,
    work: &mut Work<'_>,
    logits: &mut [f32],
    tokens: &[u32],
) -> Result<VerifiedPrefix, Error> {
    let c = model.config();
    let mut next = 0;
    let mut consumed = 0;
    for x in work.x.chunks_exact(c.dim) {
        let mut best = 0.;
        visit_classifier(model, x, &mut work.norm[..c.dim], logits, |first, rows| {
            for (j, &score) in rows.iter().enumerate() {
                let index = first + j;
                if index == 0 || score > best {
                    best = score;
                    next = u32::try_from(index).map_err(|_| Error::SizeOverflow)?;
                }
            }
            Ok(())
        })?;
        consumed += 1;
        if tokens.get(consumed) != Some(&next) {
            break;
        }
    }
    Ok(VerifiedPrefix { consumed, next })
}

fn visit_classifier(
    model: &mut impl Weights,
    x: &[f32],
    norm: &mut [f32],
    logits: &mut [f32],
    mut visit: impl FnMut(usize, &[f32]) -> Result<(), Error>,
) -> Result<(), Error> {
    model.rms(Tensor::FinalNorm, x, norm)?;
    let vocab = model.config().vocab;
    for first in (0..vocab).step_by(logits.len()) {
        let count = logits.len().min(vocab - first);
        let rows = &mut logits[..count];
        model.classifier_rows(norm, first, rows)?;
        visit(first, rows)?;
    }
    Ok(())
}

impl History<'_> {
    fn block<'e>(
        &mut self,
        model: &mut impl Weights,
        w: &mut Work<'_>,
        tokens: &[u32],
        start: usize,
        embedding: &impl Fn(usize) -> Option<&'e [f32]>,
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
            if let Some(row) = embedding(start + j) {
                if row.len() != c.dim {
                    return Err(Error::Length);
                }
                x.copy_from_slice(row);
            } else {
                model.embedding(token as usize, x)?;
            }
            for (i, cs) in trig.chunks_exact_mut(2).enumerate() {
                let angle = (start + j) as f32
                    / libm::powf(model.rope_theta(), (2 * i) as f32 / head as f32);
                (cs[0], cs[1]) = (libm::cosf(angle), libm::sinf(angle));
            }
        }
        for l in 0..c.layers {
            model.rms_many(Tensor::AttentionNorm(l), w.x, w.norm)?;
            model.project_many(Tensor::Query(l), w.norm, &mut w.q_gate[..w.x.len()], batch)?;
            let base = l * self.capacity * kv;
            let range = base..base + limit * kv;
            match &mut self.cache {
                Cache::F32 { keys, values } => {
                    let (keys, values) = (&mut keys[range.clone()], &mut values[range]);
                    model.project_many(Tensor::Key(l), w.norm, &mut keys[start * kv..], batch)?;
                    rotate_rows(
                        &mut keys[start * kv..],
                        kv,
                        w.trig,
                        head,
                        model.split_rope(),
                    );
                    model.project_many(
                        Tensor::Value(l),
                        w.norm,
                        &mut values[start * kv..],
                        batch,
                    )?;
                    attend_tile(c, w, keys, values, self.scores, start, model.split_rope());
                }
                Cache::Bf16 { keys, values } => {
                    let (keys, values) = (&mut keys[range.clone()], &mut values[range]);
                    // No additional scratch: the attention output is still dead.
                    let tmp = &mut w.context_up[..batch * kv];
                    model.project_many(Tensor::Key(l), w.norm, tmp, batch)?;
                    rotate_rows(tmp, kv, w.trig, head, model.split_rope());
                    for (dst, &v) in keys[start * kv..].iter_mut().zip(tmp.iter()) {
                        *dst = compact(v);
                    }
                    model.project_many(Tensor::Value(l), w.norm, tmp, batch)?;
                    for (dst, &v) in values[start * kv..].iter_mut().zip(tmp.iter()) {
                        *dst = compact(v);
                    }
                    attend_tile(c, w, keys, values, self.scores, start, model.split_rope());
                }
            }
            model.project_many(
                Tensor::AttentionOut(l),
                &w.context_up[..w.x.len()],
                w.norm,
                batch,
            )?;
            add(w.x, w.norm);
            model.rms_many(Tensor::FfnNorm(l), w.x, w.norm)?;
            let gate = &mut w.q_gate[..batch * c.hidden];
            let up = &mut w.context_up[..batch * c.hidden];
            model.project_many(Tensor::Gate(l), w.norm, gate, batch)?;
            model.project_many(Tensor::Up(l), w.norm, up, batch)?;
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                *g = silu(*g) * u;
            }
            model.project_many(Tensor::Down(l), gate, w.norm, batch)?;
            add(w.x, w.norm);
        }
        Ok(())
    }
}

fn rotate_rows(x: &mut [f32], width: usize, trig: &[f32], head: usize, split: bool) {
    for (r, trig) in x.chunks_exact_mut(width).zip(trig.chunks_exact(head)) {
        rope(r, trig, split);
    }
}

fn attend_tile<T: CacheValue>(
    c: Config,
    w: &mut Work<'_>,
    keys: &[T],
    values: &[T],
    scores: &mut [f32],
    start: usize,
    split: bool,
) {
    let group = c.heads / c.kv_heads;
    let (queries, extra1) = w.q_gate.split_at_mut(w.x.len());
    let (contexts, extra2) = w.context_up.split_at_mut(w.x.len());
    rotate_rows(queries, c.dim, w.trig, c.head(), split);
    for (j, (q, ctx)) in queries
        .chunks_exact(c.dim)
        .zip(contexts.chunks_exact_mut(c.dim))
        .enumerate()
    {
        let n = start + j + 1;
        let (keys, values) = (&keys[..n * c.kv()], &values[..n * c.kv()]);
        let scores = &mut scores[..n];
        if n <= extra1.len() && group.is_multiple_of(3) {
            attention(
                c,
                q,
                ctx,
                keys,
                values,
                [scores, &mut extra1[..n], &mut extra2[..n]],
            );
        } else if n <= extra1.len() && group.is_multiple_of(2) {
            attention(c, q, ctx, keys, values, [scores, &mut extra1[..n]]);
        } else {
            attention(c, q, ctx, keys, values, [scores]);
        }
    }
}

// Process N adjacent queries sharing the same KV head. Each lane keeps its
// own accumulation in the original channel and time order.
fn attention<T: CacheValue, const N: usize>(
    c: Config,
    queries: &[f32],
    context_vec: &mut [f32],
    keys: &[T],
    values: &[T],
    scores: [&mut [f32]; N],
) {
    if !c.head().is_multiple_of(8) {
        // Config validation guarantees an even RoPE width.
        attention_blocks::<2, 2, _, N>(c, queries, context_vec, keys, values, scores);
    } else if cfg!(target_arch = "riscv32") && N > 1 {
        // Limit live PV sums when sharing a P4 value across multiple heads.
        attention_blocks::<8, 4, _, N>(c, queries, context_vec, keys, values, scores);
    } else {
        attention_blocks::<8, 8, _, N>(c, queries, context_vec, keys, values, scores);
    }
}

fn attention_blocks<const WIDTH: usize, const PV: usize, T: CacheValue, const N: usize>(
    c: Config,
    queries: &[f32],
    context_vec: &mut [f32],
    keys: &[T],
    values: &[T],
    scores: [&mut [f32]; N],
) {
    let (kv, head) = (c.kv(), c.head());
    let scale = libm::sqrtf(head as f32);
    let groups_per_kv = (c.heads / c.kv_heads) / N;
    for (i, (q, weighted)) in queries
        .chunks_exact(N * head)
        .zip(context_vec.chunks_exact_mut(N * head))
        .enumerate()
    {
        let offset = i / groups_per_kv * head;
        // For an unshared head the host can vectorize contiguous BF16
        // expansion directly. ESP benefits from fixed-size channel blocks.
        #[cfg(not(any(target_arch = "xtensa", target_arch = "riscv32")))]
        if N == 1 {
            let mut max = f32::NEG_INFINITY;
            for (score, k) in scores[0].iter_mut().zip(keys.chunks_exact(kv)) {
                *score = q
                    .iter()
                    .zip(&k[offset..][..head])
                    .fold(0., |sum, (&x, &v)| sum + x * v.expand())
                    / scale;
                max = max.max(*score);
            }
            let mut sum = 0.;
            for s in &mut *scores[0] {
                *s = libm::expf(*s - max);
                sum += *s;
            }
            weighted.fill(0.);
            for (&s, v) in scores[0].iter().zip(values.chunks_exact(kv)) {
                let a = s / sum;
                for (o, &v) in weighted.iter_mut().zip(&v[offset..][..head]) {
                    *o += a * v.expand();
                }
            }
            continue;
        }
        let mut q = q.as_chunks::<WIDTH>().0.chunks_exact(head / WIDTH);
        let queries: [_; N] = core::array::from_fn(|_| q.next().unwrap());
        let mut max = [f32::NEG_INFINITY; N];
        for (t, k) in keys.chunks_exact(kv).enumerate() {
            let mut acc = [0.; N];
            for (i, block) in k[offset..][..head]
                .as_chunks::<WIDTH>()
                .0
                .iter()
                .enumerate()
            {
                let key = block.map(CacheValue::expand);
                for lane in 0..N {
                    for (&x, k) in queries[lane][i].iter().zip(key) {
                        acc[lane] += x * k;
                    }
                }
            }
            for lane in 0..N {
                let score = acc[lane] / scale;
                scores[lane][t] = score;
                max[lane] = max[lane].max(score);
            }
        }
        for lane in 0..N {
            crate::attention::normalize_scores(scores[lane], max[lane]);
        }
        // Keep one block of channels live across the causal prefix. Each
        // score is normalized once and each output is written just once.
        let mut rows = weighted.as_chunks_mut::<PV>().0.chunks_exact_mut(head / PV);
        let output: [_; N] = core::array::from_fn(|_| rows.next().unwrap());
        for (i, start) in (offset..offset + head).step_by(PV).enumerate() {
            let mut sums = [[0.; PV]; N];
            for (t, v) in values.chunks_exact(kv).enumerate() {
                let block: [T; PV] = v[start..][..PV].try_into().unwrap();
                let values = block.map(CacheValue::expand);
                for lane in 0..N {
                    let weight = scores[lane][t];
                    for (o, v) in sums[lane].iter_mut().zip(values) {
                        *o += weight * v;
                    }
                }
            }
            for lane in 0..N {
                output[lane][i] = sums[lane];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::compact;

    #[test]
    fn bf16_rounds_midpoints_to_even_and_preserves_nan() {
        for (raw, want) in [
            (0x3f808000, 0x3f80),
            (0x3f818000, 0x3f82),
            (0xbf818000, 0xbf82),
            (0x80000000, 0x8000),
            (0x7f800000, 0x7f80),
            (0x00008001, 1),
        ] {
            assert_eq!(compact(f32::from_bits(raw)), want);
        }
        assert!(f32::from_bits(u32::from(compact(f32::from_bits(0x7f800001))) << 16).is_nan());
    }
}
