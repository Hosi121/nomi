//! Quantized self-attention with a 64-key online softmax tile. Each query
//! keeps one row of accumulators, independently of the sequence length.
use super::{Aligned, BlockKernel, RowExecutor, RowWork, product, wide::round_f32};
use crate::{
    Error,
    graph::{Span, separate},
    quant::Rounding,
};
use serde::{Deserialize, Serialize};

// Match the P4 attention kernel independently of pointwise contraction.
#[cfg(not(all(feature = "esp32p4-fp", target_arch = "riscv32")))]
use libm::fmaf as fused;
#[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
use nomi_esp_kernels::mul_add as fused;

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
    fused(table[i + 1] - table[i], pos - i as f32, table[i])
}

#[inline(always)]
fn truncate(value: f32) -> u32 {
    #[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
    return nomi_esp_kernels::trunc_unsigned(value);
    #[cfg(not(all(feature = "esp32p4-fp", target_arch = "riscv32")))]
    return value as u32;
}

#[inline(always)]
fn precise(table: &[f32], distance: f32) -> f32 {
    if distance >= 32. {
        return 0.;
    }
    // Distances are nonnegative. Multiplication by 64 is exact and
    // the last finite in-range index is 2047. NaN propagates through d.
    let i = truncate(distance * 64.) as usize & 2047;
    exp_at(table, i, distance)
}

#[inline(always)]
fn exp_at(table: &[f32], i: usize, distance: f32) -> f32 {
    // i < 2048, so i / 64 is exact. Compute the negative residual
    // directly since every polynomial step uses the same sign.
    #[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
    let r = nomi_esp_kernels::mul_sub(i as f32, 1. / 64., distance);
    #[cfg(not(all(feature = "esp32p4-fp", target_arch = "riscv32")))]
    let r = i as f32 * (1. / 64.) - distance;
    // The P4 softmax evaluates all three Horner steps with one rounding
    // each. One ulp here can move the output across a half-even tie.
    let p = fused(r, 1. / 6., 0.5);
    let p = fused(r, p, 1.);
    table[i] * fused(r, p, 1.)
}

struct WordScores<'a> {
    table: &'a [f32; 2048],
    cutoff: usize,
}

impl<'a> WordScores<'a> {
    fn new(table: &'a [f32; 2048]) -> Self {
        // The Horner factor is in [0, 1]. Even for a nonmonotone LUT,
        // every entry after this point scales to strictly less than one.
        let cutoff = table
            .iter()
            .rposition(|&x| x >= 1. / 536870912.)
            .map_or(0, |i| i + 1);
        Self { table, cutoff }
    }
}

fn tile_weights(weights: &mut [u32], scores: &WordScores<'_>, peak: f32, mut sum: f32) -> f32 {
    // Keep the floating-point sum in key order, including contributions
    // that truncate to zero for the integer products.
    if peak.is_finite() {
        // From 2^24 on, the next FP32 value is at least two units away.
        // A contribution below one can change neither the sum nor the
        // integer coefficient. Recheck after each peak rescaling.
        let table = if sum >= 16777216. {
            &scores.table[..scores.cutoff]
        } else {
            &scores.table[..]
        };
        for weight in weights {
            let distance = peak - f32::from_bits(*weight);
            // A finite peak implies no NaN scores. 64 is an exact scale,
            // so the index check also covers the cutoff at distance 32.
            let i = truncate(distance * 64.) as usize;
            if i >= table.len() {
                *weight = 0;
                continue;
            }
            let e = exp_at(table, i, distance) * 536870912.;
            sum += e;
            *weight = truncate(e);
        }
    } else {
        // Preserve Rust's NaN-to-zero cast on overflowing logit scales.
        for weight in weights {
            let e = precise(scores.table, peak - f32::from_bits(*weight)) * 536870912.;
            sum += e;
            *weight = e as u32;
        }
    }
    sum
}

#[test]
fn exponential_indices_include_each_boundary_and_the_cutoff() {
    let table = core::array::from_fn::<_, 2048, _>(|i| (i + 1) as f32 / 2048.);
    for index in 0..=2048 {
        let x = index as f32 / 64.;
        for distance in [x.next_down().max(0.), x, x.next_up()] {
            let expected = if distance < 32. {
                let i = (distance * 64.) as usize;
                let d = distance - i as f32 * (1. / 64.);
                let p = libm::fmaf(-d, 1. / 6., 0.5);
                table[i] * libm::fmaf(-d, libm::fmaf(-d, p, 1.), 1.)
            } else {
                0.
            };
            assert_eq!(precise(&table, distance).to_bits(), expected.to_bits());
        }
    }
    assert_eq!(precise(&table, f32::INFINITY), 0.);
    assert!(precise(&table, f32::NAN).is_nan());
    // Separate FP32 multiply and subtract give 0x3f7fe6b4 here.
    let x = f32::from_bits(0x39ca6600);
    assert_eq!(precise(&[1.], x).to_bits(), 0x3f7fe6b5);
}

#[test]
fn tile_weights_keep_ordered_sums_across_the_exponential_cutoff() {
    let table = core::array::from_fn(|i| libm::expf(-(i as f32) / 64.));
    let lookup = WordScores::new(&table);
    for i in 0..=2048 {
        let d = i as f32 / 64.;
        let scores = [
            -d.next_down().max(0.),
            -d,
            -d.next_up(),
            f32::NEG_INFINITY,
            -31.5,
            -0.,
            0.,
        ];
        for initial in [1.25, 16777215., 16777216., 536870912.] {
            let mut row = scores.map(f32::to_bits);
            let mut expected = initial;
            let reference = scores.map(|x| {
                let e = precise(&table, -x) * 536870912.;
                expected += e;
                e as u32
            });
            let actual = tile_weights(&mut row, &lookup, 0., initial);
            assert_eq!(actual.to_bits(), expected.to_bits());
            assert_eq!(row, reference);
        }
    }
    let mut row = [f32::INFINITY.to_bits(), 0];
    assert!(tile_weights(&mut row, &lookup, f32::INFINITY, 0.).is_nan());
    assert_eq!(row, [0, 0]);
    let mut table = [0.; 2048];
    table[2045] = 1. / 536870912.;
    table[2047] = (1.0f32 / 536870912.).next_down();
    let lookup = WordScores::new(&table);
    assert_eq!(lookup.cutoff, 2046);
    for initial in [0., 16777215., 16777216., 16777218.] {
        let mut row = [(-2047.0f32 / 64.).to_bits(), (-2045.0f32 / 64.).to_bits()];
        let sum = tile_weights(&mut row, &lookup, 0., initial);
        assert_eq!(row, [0, 1]);
        assert_eq!(sum, (initial + 1.0f32.next_down()) + 1.);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Layout {
    Rows,
    Values,
    KeysAndValues,
}

struct ByteScores<'a> {
    table: &'a [f32; 2048],
    scores: &'a [u8; 512],
    signed: bool,
    words: Option<[u32; 256]>,
    zero_distance: u32,
    layout: Layout,
}

fn zero_distance(scores: &[u8; 512], shift: u8) -> u32 {
    // A nonzero final entry persists for every clamped index.
    match scores.iter().rposition(|&x| x != 0) {
        Some(511) => u32::MAX,
        Some(last) => (last as u32 + 1) << shift,
        None => 0,
    }
}

#[test]
fn zero_distance_requires_an_all_zero_suffix() {
    let mut scores = [0; 512];
    assert_eq!(zero_distance(&scores, 21), 0);
    scores[0] = 127;
    scores[88] = 1;
    assert_eq!(zero_distance(&scores, 3), 89 << 3);
    scores[510] = 1;
    assert_eq!(zero_distance(&scores, 21), 511 << 21);
    scores[511] = 1;
    assert_eq!(zero_distance(&scores, 0), u32::MAX);
}

fn scalar_sum(acc: &mut [i32], factors: &[i8], values: &[i8]) {
    for (&e, value) in factors.iter().zip(values.chunks_exact(acc.len())) {
        if e != 0 {
            for (t, &x) in acc.iter_mut().zip(value) {
                *t += i32::from(e as u8) * i32::from(x);
            }
        }
    }
}

fn blocked_dots(backend: &impl BlockKernel, query: &[i8], keys: &[i8], dots: &mut [i32]) {
    let width = query.len();
    if dots.len() == 64 && backend.attention_project(query, keys, width * 16, dots, false) {
        return;
    }
    let (groups, tail) = dots.as_chunks_mut::<16>();
    let (blocks, rows) = keys.split_at(groups.len() * width * 16);
    for (sums, weights) in groups.iter_mut().zip(blocks.chunks_exact(width * 16)) {
        sums.fill(0);
        if !backend.accumulate(sums, query, weights) {
            for (&q, taps) in query.iter().zip(weights.chunks_exact(16)) {
                for (sum, &k) in sums.iter_mut().zip(taps) {
                    *sum += i32::from(k) * i32::from(q);
                }
            }
        }
    }
    // Rows left after whole 16-key groups are still contiguous, so the
    // ordinary key dot kernel can handle even a single trailing token.
    if !tail.is_empty() && backend.attention_dots(query, rows, false, tail) {
        return;
    }
    for (dot, row) in tail.iter_mut().zip(rows.chunks_exact(width)) {
        *dot = query
            .iter()
            .zip(row)
            .map(|(&q, &k)| i32::from(q) * i32::from(k))
            .sum();
    }
}

#[test]
fn blocked_keys_send_only_unpacked_rows_to_the_tail_kernel() {
    struct LastKey(core::cell::Cell<bool>);
    impl BlockKernel for LastKey {
        fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
            false
        }
        fn attention_dots(&self, query: &[i8], keys: &[i8], wide: bool, dots: &mut [i32]) -> bool {
            assert!(!wide);
            assert_eq!(query.len(), 64);
            assert_eq!(keys, &[-3; 64]);
            assert_eq!(dots.len(), 1);
            self.0.set(true);
            dots[0] = -192;
            true
        }
    }
    let mut keys = [2; 17 * 64];
    keys[16 * 64..].fill(-3);
    let mut dots = [0; 17];
    let backend = LastKey(core::cell::Cell::new(false));
    blocked_dots(&backend, &[1; 64], &keys, &mut dots);
    assert!(backend.0.get());
    assert_eq!(dots[..16], [128; 16]);
    assert_eq!(dots[16], -192);
}

/// Full panels at the start of one 64-channel, blocked INT8 query.
/// Each key panel contains four matrices of 64 × 16 elements. Each
/// value strip contains all tokens for 16 consecutive output channels.
pub struct BytePanels<'a> {
    pub query: &'a [i8; 64],
    pub keys: &'a [[i8; 4096]],
    pub values: &'a [i8],
    pub scores: &'a [u32; 256],
    pub shift: u8,
    pub zero_distance: u32,
    pub acc: &'a mut [i32; 64],
    pub dots: &'a mut [i32; 64],
    pub factors: &'a mut [i8; 64],
    state: ByteState<'a>,
}

impl BytePanels<'_> {
    #[inline(always)]
    pub fn peak(&self) -> i32 {
        self.state.peak
    }

    /// True when even this upper bound would keep the current peak and
    /// land in the all-zero suffix of the score table.
    #[inline(always)]
    pub fn excludes(&self, upper: i32) -> bool {
        let peak = self.peak();
        peak >= upper && peak.abs_diff(upper) >= self.zero_distance
    }

    /// Apply the ordered FP32 recurrence even for an empty panel.
    #[inline(always)]
    pub fn advance(&mut self, backend: &impl BlockKernel, next: i32, subtotal: u32) {
        self.state.advance(backend, self.acc, next, subtotal);
    }
}

#[derive(Clone, Copy)]
struct ByteState<'a> {
    table: &'a [f32; 2048],
    logit_scale: f32,
    peak: i32,
    sum: f32,
}

impl<'a> ByteState<'a> {
    fn new(table: &'a [f32; 2048], logit_scale: f32) -> Self {
        Self {
            table,
            logit_scale,
            peak: i32::MIN,
            sum: 0.,
        }
    }
    #[inline(always)]
    fn finish(&self, a: &Attention, acc: &[i32], out: &mut [i8]) {
        let inv = (a.value_scale * (1. / 127.)) / self.sum;
        for (o, &v) in out.iter_mut().zip(acc.iter()) {
            *o = Rounding::HalfEven.to_i8(v as f32 * inv * a.output_scale);
        }
    }

    #[inline(always)]
    fn advance(&mut self, backend: &impl BlockKernel, acc: &mut [i32], next: i32, subtotal: u32) {
        if self.peak != i32::MIN && next > self.peak {
            let scale = interpolated(self.table, (next - self.peak) as f32 * self.logit_scale);
            self.sum *= scale;
            if !backend.attention_rescale(acc, scale) {
                for x in acc {
                    *x = (*x as f32 * scale) as i32;
                }
            }
        }
        self.peak = next;
        self.sum = fused(subtotal as f32, 1. / 127., self.sum);
    }
}

impl ByteScores<'_> {
    fn try_bounds(&self, pitch: usize, tokens: usize) -> bool {
        // On the P4, probing a box pays off only for narrow score tables.
        // This affects scheduling only. Every skipped panel still needs
        // its own proof against the exact zero distance.
        pitch == 64
            && self.layout == Layout::KeysAndValues
            && self.words.is_some()
            && tokens >= 128
            && tokens % 64 <= 1
            && self.zero_distance <= 1024
    }
}

const GROUP: usize = 4;

/// Four independent queries share the current 4 KiB K and V panels.
/// Their running sums and peaks stay separate. The temporary dot products
/// and factors live only until the current query's V projection completes.
pub struct ByteGroup<'a> {
    /// Optional maxima and minima of full panels after the first.
    pub bounds: &'a [[i8; 128]],
    /// Count the query-panel pairs whose LUT factors are all zero.
    pub skipped: usize,
    pub queries: &'a [[i8; 64]; GROUP],
    pub keys: &'a [[i8; 4096]],
    pub values: &'a [i8],
    pub scores: &'a [u32; 256],
    pub shift: u8,
    pub zero_distance: u32,
    pub acc: &'a mut [[i32; 64]; GROUP],
    pub dots: &'a mut [i32; 64],
    pub factors: &'a mut [i8; 64],
    states: [ByteState<'a>; GROUP],
}

impl ByteGroup<'_> {
    /// Visit all four query states for the current panel. Each visit must
    /// call `advance` and accumulate the corresponding value contribution.
    /// The temporary dots and factors are overwritten on the next visit.
    #[inline(always)]
    pub fn for_each(&mut self, mut visit: impl FnMut(&mut BytePanels<'_>)) {
        for i in 0..GROUP {
            let mut row = BytePanels {
                query: &self.queries[i],
                keys: self.keys,
                values: self.values,
                scores: self.scores,
                shift: self.shift,
                zero_distance: self.zero_distance,
                acc: &mut self.acc[i],
                dots: self.dots,
                factors: self.factors,
                state: self.states[i],
            };
            visit(&mut row);
            self.states[i].peak = row.state.peak;
            self.states[i].sum = row.state.sum;
        }
    }
}

// Keep the worker's four accumulators in a different frame from the single
// query and halfword paths. Declined groups are retried from the original Q.
#[inline(never)]
fn byte_group(
    queries: &[[i8; 64]; GROUP],
    [keys, values]: [&[i8]; 2],
    output: &mut [i8],
    a: &Attention,
    lookup: &ByteScores<'_>,
    backend: &impl BlockKernel,
    bounds: &[[i8; 128]],
) -> Option<usize> {
    let scores = lookup.words.as_ref()?;
    let (keys, tail) = keys.as_chunks::<4096>();
    if keys.is_empty() || tail.len() > 64 {
        return None;
    }
    let mut acc = Aligned([[0i32; 64]; GROUP]);
    let mut dots = Aligned([0i32; 64]);
    let mut factors = Aligned([0i8; 64]);
    let mut group = ByteGroup {
        bounds,
        skipped: 0,
        queries,
        keys,
        values,
        scores,
        shift: a.index_shift,
        zero_distance: lookup.zero_distance,
        acc: &mut acc.0,
        dots: &mut dots.0,
        factors: &mut factors.0,
        states: [ByteState::new(lookup.table, a.logit_scale); GROUP],
    };
    if !backend.attention_group(&mut group) {
        return None;
    }
    // A class token leaves one final contiguous key. Its peak update must
    // still follow every complete panel of this query, even at zero weight.
    for (i, out) in output.chunks_exact_mut(64).enumerate() {
        let state = &mut group.states[i];
        let sums = &mut group.acc[i];
        if !tail.is_empty() {
            let mut dot = [0i32; 1];
            if !backend.attention_dots(&queries[i], tail, false, &mut dot) {
                return None;
            }
            let peak = state.peak.max(dot[0]);
            let factor = scores[(((peak - dot[0]) as u32) >> a.index_shift).min(255) as usize];
            state.advance(backend, sums, peak, factor);
            if factor != 0
                && !backend.attention_project(
                    &[factor as i8],
                    &values[keys.len() * 1024..],
                    values.len() / 4,
                    sums,
                    true,
                )
            {
                return None;
            }
        }
        state.finish(a, sums, out);
    }
    Some(group.skipped)
}

// Keep the panel bounds in pending outputs, then recompute that tail
// through the ordinary grouped path. No extra arena or allocation.
fn byte_band(
    mut q: &[i8],
    [k, v]: [&[i8]; 2],
    mut band: &mut [i8],
    pitch: usize,
    a: &Attention,
    lookup: &ByteScores<'_>,
    backend: &impl BlockKernel,
) {
    if pitch == 64 && lookup.layout == Layout::KeysAndValues && lookup.words.is_some() {
        let panels = k.as_chunks::<4096>().0;
        let mut test =
            lookup.try_bounds(pitch, k.len() / 64) && band.len() >= (panels.len() - 1) * 512;
        let len = panels.len().saturating_sub(1) * 128;
        let mut saved = 0;
        let mut seen = 0;
        while let Some((queries, rest)) = q.split_at_checked(GROUP * 64) {
            let queries = queries.as_chunks::<64>().0.try_into().unwrap();
            let (out, tail) = band.split_at_mut(GROUP * 64);
            let mut bounds: &[[i8; 128]] = &[];
            if test && tail.len() >= len {
                let start = tail.len() - len;
                let boxes = tail[start..].as_chunks_mut::<128>().0;
                if seen == 0 {
                    test = backend.attention_bounds(&panels[1..], boxes);
                }
                if test {
                    bounds = boxes;
                }
            }
            let Some(skipped) = byte_group(queries, [k, v], out, a, lookup, backend, bounds) else {
                break;
            };
            saved += skipped;
            seen += GROUP;
            // Sample 16 queries. Stop paying for upper bounds if fewer
            // than one eighth of the eligible panels could be skipped.
            if seen == 16 && saved < bounds.len() * 2 {
                test = false;
            }
            q = rest;
            band = &mut band[GROUP * 64..];
        }
    }
    for (query, out) in q.chunks_exact(pitch).zip(band.chunks_exact_mut(pitch)) {
        byte_row(query, k, v, out, a, lookup, backend);
    }
}
#[inline(never)]
fn byte_row(
    query: &[i8],
    keys: &[i8],
    values: &[i8],
    out: &mut [i8],
    a: &Attention,
    lookup: &ByteScores<'_>,
    backend: &impl BlockKernel,
) {
    let width = query.len();
    let mut state = ByteState::new(lookup.table, a.logit_scale);
    let mut acc = Aligned([0i32; 64]);
    let mut dots = Aligned([0i32; 64]);
    let mut factors = Aligned([0i8; 64]);
    let mut done = 0;
    if lookup.layout == Layout::KeysAndValues
        && let Some(scores) = &lookup.words
        && let Ok(query) = query.try_into()
        && keys.len() >= 4096
    {
        let mut panels = BytePanels {
            query,
            keys: keys.as_chunks::<4096>().0,
            values,
            scores,
            shift: a.index_shift,
            zero_distance: lookup.zero_distance,
            acc: &mut acc.0,
            dots: &mut dots.0,
            factors: &mut factors.0,
            state,
        };
        if backend.attention_panels(&mut panels) {
            done = keys.len() / 4096;
            state.peak = panels.state.peak;
            state.sum = panels.state.sum;
        }
    }
    let acc = &mut acc.0[..width];
    for (tile, k) in keys.chunks(width * 64).enumerate().skip(done) {
        let dots = &mut dots.0[..k.len() / width];
        if lookup.layout == Layout::KeysAndValues {
            blocked_dots(backend, query, k, dots);
        } else if !backend.attention_dots(query, k, false, dots) {
            for (dot, key) in dots.iter_mut().zip(k.chunks_exact(width)) {
                *dot = backend
                    .wide_dot(
                        bytemuck::cast_slice(query),
                        bytemuck::cast_slice(key),
                        [1, 1],
                    )
                    .map(|d| d as i32)
                    .unwrap_or_else(|| {
                        query
                            .iter()
                            .zip(key)
                            .map(|(&x, &y)| i32::from(x) * i32::from(y))
                            .sum()
                    });
            }
        }
        let factors = &mut factors.0[..dots.len()];
        let (next, subtotal) = lookup
            .words
            .as_ref()
            .and_then(|words| {
                backend.attention_scores_sparse(
                    dots,
                    state.peak,
                    a.index_shift,
                    words,
                    factors,
                    lookup.zero_distance,
                )
            })
            .unwrap_or_else(|| {
                let next = dots.iter().copied().fold(state.peak, i32::max);
                let mut subtotal = 0u32;
                for (&dot, factor) in dots.iter().zip(factors.iter_mut()) {
                    let idx = (((next - dot) as u32) >> a.index_shift).min(511) as usize;
                    *factor = lookup.scores[idx] as i8;
                    subtotal += u32::from(lookup.scores[idx]);
                }
                (next, subtotal)
            });
        state.advance(backend, acc, next, subtotal);
        // The subtotal uses unsigned magnitudes. A zero subtotal proves
        // every factor vanished, even for unsigned tables.
        if subtotal != 0 {
            if lookup.layout != Layout::Rows {
                // Each strip holds 16 adjacent channels for all keys. This
                // is precisely the dense 16-output filter layout, including
                // the short final tile which can use the portable path.
                let strip = values.len() / width * 16;
                let offset = tile * 64 * 16;
                if !lookup.signed
                    || !backend.attention_project(factors, &values[offset..], strip, acc, true)
                {
                    for (sums, group) in acc
                        .as_chunks_mut::<16>()
                        .0
                        .iter_mut()
                        .zip(values.chunks_exact(strip))
                    {
                        let v = &group[offset..][..factors.len() * 16];
                        if !lookup.signed || !backend.accumulate(sums, factors, v) {
                            scalar_sum(sums, factors, v);
                        }
                    }
                }
            } else {
                let v = &values[tile * width * 64..][..k.len()];
                if !lookup.signed || !backend.weighted_sum(acc, factors, v) {
                    scalar_sum(acc, factors, v);
                }
            }
        }
    }
    state.finish(a, acc, out);
}
fn half(bytes: &[i8]) -> i32 {
    i32::from(i16::from_le_bytes([bytes[0] as u8, bytes[1] as u8]))
}

// P4 combines the weighted value as two signed words, each converted to
// FP32 before the final multiply-add. Casting the whole i64 rounds once
// and can differ by one ulp. Only this tiled P·V kernel uses that split.
#[inline(always)]
fn weighted_value(total: i64) -> f32 {
    let low = total as i32;
    // At most 64 u32 weights times signed 16-bit values fit in 54 bits.
    let high = (total >> 32) as i32 + i32::from(low < 0);
    fused(high as f32, 4294967296., low as f32)
}

#[test]
fn weighted_values_round_signed_words_before_combining() {
    for x in [i32::MIN, -1, 0, 1, i32::MAX] {
        assert_eq!(weighted_value(i64::from(x)), x as f32);
    }
    let total = 5_368_709_377i64;
    assert_eq!((total as f32).to_bits(), 0x4fa00001);
    assert_eq!(weighted_value(total).to_bits(), 0x4fa00000);
    assert_eq!(weighted_value(-total).to_bits(), 0xcfa00000);
}

// A private transpose can already group the eight value channels used
// by one INT16 vector. Exposed tensors retain their original row order.
#[derive(Clone, Copy)]
enum WordValues<'a> {
    Rows(&'a [i8]),
    Blocks(&'a [i8], usize),
}

impl WordValues<'_> {
    fn project(
        &self,
        tile: usize,
        weights: &[u32],
        totals: &mut [i64],
        backend: &impl BlockKernel,
    ) {
        // One 128-bit load holds four coefficients, including the last
        // four rows of a 300-token decoder's 44-row tile.
        let full = weights.len() / 4 * 4;
        let (v, stride, lanes, done) = match *self {
            Self::Rows(data) => {
                let pitch = totals.len() * 2;
                let v = &data[tile * 64 * pitch..][..weights.len() * pitch];
                let ok = full > 0
                    && backend.weighted_sum16(totals, &weights[..full], &v[..full * pitch]);
                (v, v.len(), totals.len(), ok)
            }
            Self::Blocks(data, stride) => {
                let v = &data[tile * 64 * 16..];
                let ok = full > 0 && backend.weighted_blocks16(totals, &weights[..full], v, stride);
                (v, stride, 8, ok)
            }
        };
        let start = if done {
            full
        } else {
            totals.fill(0);
            0
        };
        if start == weights.len() {
            return;
        }
        let pitch = 2 * lanes;
        for (group, block) in totals.chunks_exact_mut(lanes).zip(v.chunks(stride)) {
            for (&weight, row) in weights[start..]
                .iter()
                .zip(block[start * pitch..].chunks_exact(pitch))
            {
                if weight != 0 {
                    for (t, x) in group.iter_mut().zip(row.chunks_exact(2)) {
                        *t += i64::from(weight) * i64::from(half(x));
                    }
                }
            }
        }
    }
}

// One tile holds successively the rounded dots, FP32 logits and weights.
// A fused backend can write the logits directly and return the new peak.
#[inline]
fn word_logits(
    q: &[i8],
    k: &[i8],
    dots: &mut [i32],
    shift: u32,
    logit: f32,
    peak: f32,
    backend: &impl BlockKernel,
) -> f32 {
    if let Some(next) = backend.attention_scores16(q, k, dots, logit, peak) {
        return next;
    }
    // The rounded dot fits in i32 since width <= unit and |q*k| <= 2^30.
    let unit = 1i64 << shift;
    if !backend.attention_dots(q, k, true, dots) {
        for (result, key) in dots.iter_mut().zip(k.chunks_exact(q.len())) {
            let dot: i64 = backend
                .wide_dot(bytemuck::cast_slice(q), bytemuck::cast_slice(key), [2, 2])
                .unwrap_or_else(|| {
                    q.chunks_exact(2)
                        .zip(key.chunks_exact(2))
                        .map(|(x, y)| i64::from(half(x)) * i64::from(half(y)))
                        .sum()
                });
            let floor = dot >> shift;
            let rem = dot & (unit - 1);
            *result =
                floor as i32 + i32::from(2 * rem > unit || (2 * rem == unit && floor & 1 != 0));
        }
    }
    if let Some(next) = backend.attention_logits(dots, logit, peak) {
        return next;
    }
    let mut next = peak;
    for dot in dots {
        let score = *dot as f32 * logit;
        next = next.max(score);
        *dot = score.to_bits() as i32;
    }
    next
}

// Keep the INT16 scratch out of the INT8 worker's stack frame. The
// per-head keys, value layout and row pitch stay fixed across this band.
#[inline(never)]
fn word_band(
    queries: &[i8],
    (keys, values): (&[i8], WordValues<'_>),
    output: &mut [i8],
    pitch: usize,
    a: &Attention,
    lookup: &WordScores<'_>,
    backend: &impl BlockKernel,
) {
    let width = pitch / 2;
    let shift = width.next_power_of_two().trailing_zeros();
    let unit = 1i64 << shift;
    let logit = a.logit_scale * unit as f32;
    let mut acc = [0f32; 64];
    let mut dots = Aligned([0i32; 64]);
    let mut totals = Aligned([0i64; 64]);
    let acc = &mut acc[..width];
    let totals = &mut totals.0[..width];
    // Both projections overwrite their whole live slice, even for a
    // short final tile. Only the accumulated value carries between tiles.
    for (q, out) in queries
        .chunks_exact(pitch)
        .zip(output.chunks_exact_mut(pitch))
    {
        acc.fill(0.);
        let mut peak = f32::NEG_INFINITY;
        let mut sum = 0.;
        for (tile, k) in keys.chunks(pitch * 64).enumerate() {
            let dots = &mut dots.0[..k.len() / pitch];
            let next = word_logits(q, k, dots, shift, logit, peak, backend);
            if peak.is_finite() && next > peak {
                let scale = precise(lookup.table, next - peak);
                sum *= scale;
                for v in acc.iter_mut() {
                    *v *= scale;
                }
            }
            peak = next;
            let weights: &mut [u32] = bytemuck::cast_slice_mut(dots);
            let sum_scaled = tile_weights(weights, lookup, peak, sum * 536870912.);
            values.project(tile, weights, totals, backend);
            sum = sum_scaled * (1. / 536870912.);
            for (v, &total) in acc.iter_mut().zip(totals.iter()) {
                let total = weighted_value(total);
                *v = fused(total, a.value_scale * (1. / 536870912.), *v);
            }
        }
        let inv = 1. / sum;
        for (o, &x) in out.chunks_exact_mut(2).zip(acc.iter()) {
            o.copy_from_slice(bytemuck::cast_slice(
                &round_f32(x * inv * a.output_scale, Rounding::HalfEven).to_le_bytes(),
            ));
        }
    }
}

impl Attention {
    pub(super) fn execute<K: BlockKernel>(
        &self,
        bank: &[u8],
        round: Rounding,
        arena: &mut [i8],
        backend: &K,
        executor: &impl RowExecutor<K>,
        layout: Layout,
    ) -> Result<(), Error> {
        let (sources, out) = separate(arena, self.dst)?;
        let [q, k, v] = self.qkv.map(|s| sources.get(s));
        let (q, k, v) = (q?, k?, v?);
        let heads = self.heads as usize;
        let width = self.width as usize;
        let pitch = product(&[width, if self.wide { 2 } else { 1 }])?;
        let batch = product(&[pitch, heads])?;
        if round != Rounding::HalfEven
            || (layout != Layout::Rows && !pitch.is_multiple_of(16))
            || (self.wide && layout == Layout::KeysAndValues)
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
        let table: &[f32; 2048] = bytemuck::try_cast_slice(self.exp_table.read(bank)?)
            .map_err(|_| Error::InvalidModel)?
            .try_into()
            .map_err(|_| Error::Length)?;
        let scores = self.score_table.read(bank)?;
        if self.wide && table.iter().any(|&e| !(0.0..=1.0).contains(&e)) {
            return Err(Error::Length);
        }
        // Only the lookup table determines whether all factors fit in
        // signed bytes. Validate it once for all queries and all tiles.
        let words = self.wide.then(|| WordScores::new(table));
        let bytes = if self.wide {
            None
        } else {
            let scores: &[u8; 512] = scores.try_into().map_err(|_| Error::Length)?;
            let signed = scores.iter().all(|&e| e <= 127);
            if !signed && tokens > i32::MAX as usize / (255 * 128) {
                return Err(Error::InvalidQuantization);
            }
            // Expand once per operator, shared read-only by both cores.
            // Replacing a 511 clamp by 255 is exact only for a constant tail.
            let words = (signed && scores[256..].iter().all(|&e| e == scores[255]))
                .then(|| core::array::from_fn(|i| u32::from(scores[i])));
            Some(ByteScores {
                table,
                scores,
                signed,
                words,
                zero_distance: zero_distance(scores, self.index_shift),
                layout,
            })
        };
        // Split only independent queries. The online softmax always visits keys
        // in the original order, including the final incomplete tile.
        // With sparse scores, work per head varies. Share each long
        // head across workers so both cores see the same mix of panels.
        let rows = if tokens >= 512 && bytes.as_ref().is_some_and(|b| b.try_bounds(pitch, tokens)) {
            tokens
        } else {
            tokens * heads
        };
        for (group, output) in out.chunks_exact_mut(rows * pitch).enumerate() {
            executor.run(
                backend,
                output,
                RowWork::new(pitch, tokens),
                |backend, first, band| {
                    let first = first + group * rows;
                    let mut row = first;
                    let mut remaining = band;
                    while !remaining.is_empty() {
                        let head = row / tokens;
                        let rows = (tokens - row % tokens).min(remaining.len() / pitch);
                        let (part, next) = remaining.split_at_mut(rows * pitch);
                        let span = head * tokens * pitch..(head + 1) * tokens * pitch;
                        let (k, v) = (&k[span.clone()], &v[span]);
                        let queries = &q[row * pitch..][..part.len()];
                        if let Some(lookup) = &bytes {
                            byte_band(queries, [k, v], part, pitch, self, lookup, backend);
                        } else if let Some(lookup) = &words {
                            let values = if layout == Layout::Values {
                                WordValues::Blocks(v, tokens * 16)
                            } else {
                                WordValues::Rows(v)
                            };
                            word_band(queries, (k, values), part, pitch, self, lookup, backend);
                        }
                        row += rows;
                        remaining = next;
                    }
                    Ok(())
                },
            )?;
        }
        Ok(())
    }
}
