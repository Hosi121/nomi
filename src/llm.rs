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
    fn validate(self) -> Result<(), Error> {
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
    fn kv(self) -> usize {
        self.kv_heads * self.head()
    }
    pub fn kv_elements(self, context: usize) -> Result<usize, Error> {
        self.validate()?;
        if context == 0 || context > self.max_context {
            return Err(Error::InvalidShape);
        }
        product(&[2, self.layers, context, self.kv()])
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
        let c = self.config;
        let required = c.arena_elements(context)?;
        if arena.len() < required {
            return Err(Error::ScratchTooSmall { required });
        }
        let (x, rest) = arena.split_at_mut(c.dim);
        let (norm, rest) = rest.split_at_mut(c.dim);
        let (q, rest) = rest.split_at_mut(c.dim);
        let (context_vec, rest) = rest.split_at_mut(c.dim);
        let (gate, rest) = rest.split_at_mut(c.hidden);
        let (up, rest) = rest.split_at_mut(c.hidden);
        let (trig, rest) = rest.split_at_mut(c.head());
        let (scores, rest) = rest.split_at_mut(context);
        let (logits, rest) = rest.split_at_mut(c.vocab);
        let cache = c.kv_elements(context)? / 2;
        let (keys, rest) = rest.split_at_mut(cache);
        let values = &mut rest[..cache];
        Ok(Session {
            model: self,
            capacity: context,
            position: 0,
            x,
            norm,
            q,
            context_vec,
            gate,
            up,
            trig,
            scores,
            logits,
            keys,
            values,
        })
    }
}

pub struct Session<'m, 'a, 's> {
    model: &'m Llama<'a>,
    capacity: usize,
    position: usize,
    x: &'s mut [f32],
    norm: &'s mut [f32],
    q: &'s mut [f32],
    context_vec: &'s mut [f32],
    gate: &'s mut [f32],
    up: &'s mut [f32],
    trig: &'s mut [f32],
    scores: &'s mut [f32],
    logits: &'s mut [f32],
    keys: &'s mut [f32],
    values: &'s mut [f32],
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
fn rope(v: &mut [f32], trig: &[f32]) {
    for head in v.chunks_exact_mut(trig.len()) {
        for (pair, cs) in head.chunks_exact_mut(2).zip(trig.chunks_exact(2)) {
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * cs[0] - b * cs[1];
            pair[1] = a * cs[1] + b * cs[0];
        }
    }
}
fn add(x: &mut [f32], v: &[f32]) {
    for (x, &v) in x.iter_mut().zip(v) {
        *x += v;
    }
}

impl Session<'_, '_, '_> {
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
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|&v| v as usize >= self.model.config.vocab)
        {
            return Err(Error::InvalidShape);
        }
        if tokens.len() > self.capacity - self.position {
            return Err(Error::ContextFull);
        }
        for &token in tokens {
            self.block(token as usize);
            self.position += 1;
        }
        norm(self.x, self.model.final_norm, self.norm);
        linear(self.model.head, self.norm, self.logits);
        Ok(self.logits)
    }

    fn block(&mut self, token: usize) {
        let model = self.model;
        let c = model.config;
        let (d, h, kv, head) = (c.dim, c.hidden, c.kv(), c.head());
        self.x.copy_from_slice(&model.embed[token * d..][..d]);
        for (i, cs) in self.trig.chunks_exact_mut(2).enumerate() {
            let angle = self.position as f32 / libm::powf(10000., (2 * i) as f32 / head as f32);
            (cs[0], cs[1]) = (libm::cosf(angle), libm::sinf(angle));
        }
        for l in 0..c.layers {
            norm(self.x, &model.att_norm[l * d..][..d], self.norm);
            linear(&model.wq[l * d * d..][..d * d], self.norm, self.q);
            let base = l * self.capacity * kv;
            let t = self.position;
            let keys = &mut self.keys[base..base + (t + 1) * kv];
            let values = &mut self.values[base..base + (t + 1) * kv];
            linear(
                &model.wk[l * kv * d..][..kv * d],
                self.norm,
                &mut keys[t * kv..],
            );
            linear(
                &model.wv[l * kv * d..][..kv * d],
                self.norm,
                &mut values[t * kv..],
            );
            rope(self.q, self.trig);
            rope(&mut keys[t * kv..], self.trig);
            for (i, (q, weighted)) in self
                .q
                .chunks_exact(head)
                .zip(self.context_vec.chunks_exact_mut(head))
                .enumerate()
            {
                let offset = i / (c.heads / c.kv_heads) * head;
                let scores = &mut self.scores[..=t];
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
            linear(&model.wo[l * d * d..][..d * d], self.context_vec, self.norm);
            add(self.x, self.norm);
            norm(self.x, &model.ffn_norm[l * d..][..d], self.norm);
            linear(&model.gate[l * h * d..][..h * d], self.norm, self.gate);
            linear(&model.up[l * h * d..][..h * d], self.norm, self.up);
            for (g, &u) in self.gate.iter_mut().zip(self.up.iter()) {
                *g = silu(*g) * u;
            }
            linear(&model.down[l * d * h..][..d * h], self.gate, self.norm);
            add(self.x, self.norm);
        }
    }
}
