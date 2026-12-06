//! Quantized self-attention with a 64-key online softmax tile. Each query
//! keeps one row of accumulators, independently of the sequence length.
use super::{product, wide::round_f32};
use crate::{
    Error,
    graph::{Span, separate},
    quant::Rounding,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Attention {
    pub qkv: [Span; 3],
    pub dst: Span,
    pub heads: u32,
    pub width: u32,
    pub wide: bool,
    pub exp_table: Span,
    pub score_table: Span,
    pub index_shift: u8,
    pub logit_scale: f32,
    pub value_scale: f32,
    pub output_scale: f32,
}

fn interpolated(table: &[f32], distance: f32) -> f32 {
    let pos = (distance * 64.).clamp(0., 1024.);
    let i = pos as usize;
    if i == 1024 {
        return table[i];
    }
    libm::fmaf(table[i + 1] - table[i], pos - i as f32, table[i])
}

fn precise(table: &[f32], distance: f32) -> f32 {
    if distance >= 32. {
        return 0.;
    }
    let i = (distance * 64.) as usize;
    let d = distance - i as f32 * (1. / 64.);
    table[i] * (1. - d * (1. - d * (0.5 - d * (1. / 6.))))
}

fn byte_row(
    query: &[i8],
    keys: &[i8],
    values: &[i8],
    out: &mut [i8],
    a: &Attention,
    table: &[f32],
    scores: &[u8],
) {
    let width = query.len();
    let mut peak = i32::MIN;
    let mut sum = 0.;
    let mut acc = [0i32; 64];
    let mut dots = [0i32; 64];
    for (k, v) in keys.chunks(width * 64).zip(values.chunks(width * 64)) {
        let mut next = peak;
        for (dot, key) in dots.iter_mut().zip(k.chunks_exact(width)) {
            *dot = query
                .iter()
                .zip(key)
                .map(|(&x, &y)| i32::from(x) * i32::from(y))
                .sum();
            next = next.max(*dot);
        }
        if peak != i32::MIN && next > peak {
            let scale = interpolated(table, (next - peak) as f32 * a.logit_scale);
            sum *= scale;
            for x in &mut acc[..width] {
                *x = (*x as f32 * scale) as i32;
            }
        }
        peak = next;
        let mut subtotal = 0u32;
        for (&dot, value) in dots.iter().zip(v.chunks_exact(width)) {
            let idx = (((peak - dot) as u32) >> a.index_shift).min(511) as usize;
            let e = i32::from(scores[idx]);
            subtotal += e as u32;
            for (t, &x) in acc.iter_mut().zip(value) {
                *t += e * i32::from(x);
            }
        }
        sum = libm::fmaf(subtotal as f32, 1. / 127., sum);
    }
    let inv = (a.value_scale * (1. / 127.)) / sum;
    for (o, v) in out.iter_mut().zip(acc) {
        *o = Rounding::HalfEven.to_i8(v as f32 * inv * a.output_scale);
    }
}
fn half(bytes: &[i8]) -> i32 {
    i32::from(i16::from_le_bytes([bytes[0] as u8, bytes[1] as u8]))
}

fn word_row(q: &[i8], keys: &[i8], values: &[i8], out: &mut [i8], a: &Attention, table: &[f32]) {
    let width = q.len() / 2;
    let shift = width.next_power_of_two().trailing_zeros();
    let unit = 1i64 << shift;
    let logit = a.logit_scale * unit as f32;
    let mut acc = [0f32; 64];
    let mut scores = [0f32; 64];
    let mut peak = f32::NEG_INFINITY;
    let mut sum = 0.;
    for (k, v) in keys.chunks(q.len() * 64).zip(values.chunks(q.len() * 64)) {
        let mut next = peak;
        for (score, key) in scores.iter_mut().zip(k.chunks_exact(q.len())) {
            let dot: i64 = q
                .chunks_exact(2)
                .zip(key.chunks_exact(2))
                .map(|(x, y)| i64::from(half(x)) * i64::from(half(y)))
                .sum();
            let floor = dot >> shift;
            let rem = dot & (unit - 1);
            let rounded = floor + i64::from(2 * rem > unit || (2 * rem == unit && floor & 1 != 0));
            *score = rounded as f32 * logit;
            next = next.max(*score);
        }
        if peak.is_finite() && next > peak {
            let scale = precise(table, next - peak);
            sum *= scale;
            for v in &mut acc[..width] {
                *v *= scale;
            }
        }
        peak = next;
        let mut totals = [0i64; 64];
        let mut sum_scaled = sum * 536870912.;
        for (&score, row) in scores.iter().zip(v.chunks_exact(q.len())) {
            let e = precise(table, peak - score) * 536870912.;
            sum_scaled += e;
            for (t, x) in totals.iter_mut().zip(row.chunks_exact(2)) {
                *t += (e as i64) * i64::from(half(x));
            }
        }
        sum = sum_scaled * (1. / 536870912.);
        for (v, total) in acc[..width].iter_mut().zip(totals) {
            *v = libm::fmaf(total as f32, a.value_scale * (1. / 536870912.), *v);
        }
    }
    let inv = 1. / sum;
    for (o, x) in out.chunks_exact_mut(2).zip(acc) {
        o.copy_from_slice(bytemuck::cast_slice(
            &round_f32(x * inv * a.output_scale, Rounding::HalfEven).to_le_bytes(),
        ));
    }
}

impl Attention {
    pub(super) fn execute(
        &self,
        bank: &[u8],
        round: Rounding,
        arena: &mut [i8],
    ) -> Result<(), Error> {
        let (sources, out) = separate(arena, self.dst)?;
        let [q, k, v] = self.qkv.map(|s| sources.get(s));
        let (q, k, v) = (q?, k?, v?);
        let heads = self.heads as usize;
        let width = self.width as usize;
        let pitch = product(&[width, if self.wide { 2 } else { 1 }])?;
        let batch = product(&[pitch, heads])?;
        if round != Rounding::HalfEven
            || !(1..=64).contains(&width)
            || q.is_empty()
            || !q.len().is_multiple_of(batch)
            || q.len() != out.len()
            || k.len() != q.len()
            || v.len() != q.len()
            || self.index_shift > 21
            || ![self.logit_scale, self.output_scale, self.value_scale]
                .iter()
                .all(|v| v.is_finite() && *v > 0.)
        {
            return Err(Error::InvalidShape);
        }
        let tokens = q.len() / batch;
        // An INT8 row can accumulate at most 127*128 per token.
        if tokens > i32::MAX as usize / (127 * 128) {
            return Err(Error::InvalidShape);
        }
        let table: &[f32] = bytemuck::try_cast_slice(self.exp_table.read(bank)?)
            .map_err(|_| Error::InvalidModel)?;
        let scores = self.score_table.read(bank)?;
        if table.len() != 2048 || (!self.wide && scores.len() != 512) {
            return Err(Error::Length);
        }
        for h in 0..heads {
            let span = h * tokens * pitch..(h + 1) * tokens * pitch;
            let (k, v) = (&k[span.clone()], &v[span.clone()]);
            for (q, o) in q[span.clone()]
                .chunks_exact(pitch)
                .zip(out[span].chunks_exact_mut(pitch))
            {
                if self.wide {
                    word_row(q, k, v, o, self, table);
                } else {
                    byte_row(q, k, v, o, self, table, scores);
                }
            }
        }
        Ok(())
    }
}
