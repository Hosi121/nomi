//! Exact greedy classification. Split embeddings keep all binary16 bits,
//! reading the remaining bits only for potential winners.
use alloc::vec;
use alloc::vec::Vec;
use nomi_model_io::{Error, ModelIo, binary16::widen};

use crate::{
    D,
    archive::{Archive, EmbeddingLayout, Tensor},
};

mod intervals;
const BATCH: usize = 128;

pub enum Embedding {
    Dense(Tensor),
    Intervals(intervals::Intervals),
    Split { start: u64, vocab: usize },
}

struct Winner {
    score: f32,
    id: Option<usize>,
}

impl Winner {
    const fn new() -> Self {
        Self {
            score: f32::NEG_INFINITY,
            id: None,
        }
    }
    fn visit(&mut self, id: usize, score: f32) {
        // Sorted token visitation preserves the first ID on equal scores.
        if score > self.score {
            self.score = score;
            self.id = Some(id);
        }
    }
}

pub struct Mask {
    pub always: Vec<bool>,
    pub first_only: [usize; 2],
}

impl Mask {
    fn blocked(&self, id: usize, first: bool) -> bool {
        self.always[id] || (first && self.first_only.contains(&id))
    }
}

impl Embedding {
    pub fn open(archive: &Archive, io: &mut impl ModelIo, vocab: usize) -> Result<Self, Error> {
        const EMBEDDING: &str = "decoder.token_embedding.weight";
        let dense = archive.tensor(EMBEDDING, vocab * D)?;
        Ok(match archive.embedding {
            EmbeddingLayout::Dense => Self::Dense(dense),
            EmbeddingLayout::Split => Self::Split {
                start: archive.region(EMBEDDING)?.0,
                vocab,
            },
            EmbeddingLayout::Intervals => {
                Self::Intervals(intervals::Intervals::open(archive, io, vocab)?)
            }
        })
    }

    pub fn row(&self, io: &mut impl ModelIo, id: usize, out: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::Intervals(bins) => bins.row(io, id, out),
            Self::Dense(tensor) => tensor.read(io, id * D, out),
            Self::Split { start, vocab } => {
                let base = id / BATCH * BATCH;
                let rows = BATCH.min(vocab - base);
                let mut high = vec![0; rows * D];
                io.read(0, start + (base * D) as u64, &mut high)?;
                read_row(io, *start + (vocab * D) as u64, id, &high, rows, out)
            }
        }
    }

    pub fn select(
        &self,
        io: &mut impl ModelIo,
        x: &[f32],
        mask: &Mask,
        first: bool,
    ) -> Result<usize, Error> {
        let mut best = Winner::new();
        let vocab = mask.always.len();
        match self {
            Self::Intervals(bins) => bins.select(io, x, mask, first, &mut best)?,
            Self::Dense(tensor) => {
                let mut weights = vec![0.; BATCH * D];
                for row in (0..vocab).step_by(BATCH) {
                    let n = BATCH.min(vocab - row);
                    let tile = &mut weights[..n * D];
                    tensor.read(io, row * D, tile)?;
                    for (i, w) in tile.chunks_exact(D).enumerate() {
                        if !mask.blocked(row + i, first) {
                            best.visit(row + i, dot(w, x));
                        }
                    }
                }
            }
            Self::Split { start, .. } => select_split(io, *start, x, mask, first, &mut best)?,
        }
        best.id.ok_or(Error::Format)
    }
}

fn dot(w: &[f32], x: &[f32]) -> f32 {
    w.iter().zip(x).map(|(a, b)| a * b).sum()
}

/// For a finite query value and a finite binary16 prefix, choose the endpoint
/// of its low-byte interval giving the largest product. Every exact product
/// is <= that FP32 product by monotonic rounding. The same property applies
/// to each ordered addition, so the final upper bound encloses the dense dot.
fn product_bound(q: f32, high: u8) -> f32 {
    if !q.is_finite() || high & 0x7c == 0x7c {
        // Infinity and NaN buckets may mix special values. Force an exact
        // evaluation for any affected row, preserving the dense NaN behavior.
        return f32::NAN;
    }
    let opposite_sign = q.is_sign_negative() != (high & 128 != 0);
    let low = if opposite_sign { 0 } else { 255 };
    q * f32::from_bits(widen(u16::from_be_bytes([high, low])))
}

fn read_row(
    io: &mut impl ModelIo,
    low_start: u64,
    id: usize,
    high: &[u8],
    rows: usize,
    w: &mut [f32],
) -> Result<(), Error> {
    let mut low = [0; D];
    io.read(0, low_start + (id * D) as u64, &mut low)?;
    for ((value, &lo), plane) in w.iter_mut().zip(&low).zip(high.chunks_exact(rows)) {
        *value = f32::from_bits(widen(u16::from_be_bytes([plane[id % BATCH], lo])));
    }
    Ok(())
}

// Each lane accumulates one token in the original feature order.
// Keep the compute tile small enough to overlap a sequential SD read.
fn add_column<const LANES: usize>(sums: &mut [f32], plane: &[u8], table: &[f32; 256]) {
    let (words, tail) = sums.as_chunks_mut::<LANES>();
    let (ids, rest) = plane.as_chunks::<LANES>();
    for (group, prefixes) in words.iter_mut().zip(ids) {
        for (sum, &prefix) in group.iter_mut().zip(prefixes) {
            *sum += table[prefix as usize];
        }
    }
    for (sum, &prefix) in tail.iter_mut().zip(rest) {
        *sum += table[prefix as usize];
    }
}

fn select_split(
    io: &mut impl ModelIo,
    start: u64,
    x: &[f32],
    mask: &Mask,
    first: bool,
    best: &mut Winner,
) -> Result<(), Error> {
    let vocab = mask.always.len();
    let mut products = vec![0.; D * 256];
    for (&q, table) in x.iter().zip(products.chunks_exact_mut(256)) {
        for (high, v) in table.iter_mut().enumerate() {
            *v = product_bound(q, high as u8);
        }
    }
    let mut weight = vec![0.; D];
    visit_tiles::<D, _, _>(
        io,
        start,
        vocab,
        &mut [0.; BATCH],
        |bounds, tile, rows| {
            let sums = &mut bounds[..rows];
            sums.fill(0.);
            const LANES: usize = if cfg!(target_arch = "xtensa") { 8 } else { 2 };
            for (plane, table) in tile.chunks_exact(rows).zip(products.as_chunks::<256>().0) {
                add_column::<LANES>(sums, plane, table);
            }
        },
        |io, bounds, tile, base, rows| {
            let sums = &bounds[..rows];
            for (r, &bound) in sums.iter().enumerate() {
                let id = base + r;
                // NaN bounds must fall through to the exact evaluation.
                if mask.blocked(id, first) || bound <= best.score {
                    continue;
                }
                read_row(io, start + (vocab * D) as u64, id, tile, rows, &mut weight)?;
                best.visit(id, dot(&weight, x));
            }
            Ok(())
        },
    )
}

fn visit_tiles<const WIDTH: usize, I: ModelIo, B: Send>(
    io: &mut I,
    start: u64,
    vocab: usize,
    bounds: &mut B,
    reduce: impl Fn(&mut B, &[u8], usize) + Sync,
    mut visit: impl FnMut(&mut I, &B, &[u8], usize, usize) -> Result<(), Error>,
) -> Result<(), Error> {
    // File reads stay on the caller. Only the ordered sums for the previous
    // tile are sent to the worker. Exact candidates are still visited by ID.
    // Whole vocabulary tiles occupy an integral number of sectors. Carry the next
    // tile's prefix with the current one, keeping every intermediate
    // transfer sector aligned without changing the packed archive.
    // Serial reads keep the archive boundaries and need no prefix copy.
    const { assert!((BATCH * WIDTH).is_multiple_of(512)) }
    let extra = if io.overlap_reads() {
        start.wrapping_neg() as usize & 511
    } else {
        0
    };
    let end = |row: usize| (row * WIDTH + extra).min(vocab * WIDTH);
    let mut high = vec![0; BATCH * WIDTH + extra];
    let mut next = vec![0; BATCH * WIDTH + extra];
    io.read(0, start, &mut high[..end(BATCH)])?;
    for base in (0..vocab).step_by(BATCH) {
        let rows = BATCH.min(vocab - base);
        let tile = &high[..rows * WIDTH];
        let mut accumulate = || reduce(bounds, tile, rows);
        let after = base + rows;
        let at = end(after);
        let carry = at - after * WIDTH;
        next[..carry].copy_from_slice(&high[tile.len()..][..carry]);
        let limit = end(after + BATCH);
        if at < limit {
            io.read_model_stream(
                start + at as u64,
                &mut next[carry..carry + limit - at],
                &mut accumulate,
            )?;
        } else {
            accumulate();
        }
        visit(io, bounds, tile, base, rows)?;
        core::mem::swap(&mut high, &mut next);
    }
    Ok(())
}

// The decoder consumes a winner only after the preceding row confirmed its input.
pub(super) const LANES: usize = 8;

impl Embedding {
    // Use an eight-lane lookup only for complete groups. The older split
    // format uses twice as many product tables per lane, so retain its
    // four-lane bound. A tight heap can still select each row independently.
    pub(super) fn scan(
        &self,
        io: &mut impl ModelIo,
        x: &[f32],
        mask: &Mask,
        tokens: &[usize],
        winners: &mut [Option<usize>; LANES],
    ) -> Result<usize, Error> {
        if tokens.len() >= LANES
            && matches!(self, Self::Intervals(_))
            && let Some(ids) =
                self.select_group::<LANES>(io, &x[..LANES * D], mask, &tokens[..LANES])?
        {
            *winners = ids;
            return Ok(LANES);
        }
        let n = tokens.len().min(4);
        if n > 1
            && let Some(ids) = self.select_group::<4>(io, &x[..n * D], mask, &tokens[..n])?
        {
            winners[..n].copy_from_slice(&ids[..n]);
            return Ok(n);
        }
        Ok(0)
    }

    fn select_group<const N: usize>(
        &self,
        io: &mut impl ModelIo,
        x: &[f32],
        mask: &Mask,
        tokens: &[usize],
    ) -> Result<Option<[Option<usize>; N]>, Error> {
        let tables = match self {
            Self::Dense(_) => return Ok(None),
            Self::Split { .. } if N == 4 => D / 2,
            Self::Split { .. } => return Ok(None),
            Self::Intervals(_) => D / 4,
        };
        debug_assert_eq!(x.len(), tokens.len() * D);
        let count = tokens.len();
        debug_assert!((2..=N).contains(&count));
        let words = tables * 256 * N;
        // Keep the aligned accumulators off the worker stack.
        let total = words + BATCH * N + 3;
        if io.largest_external_block() < total * 4 + (128 << 10) {
            return Ok(None);
        }
        let Ok(mut memory) = nomi_model_io::FeatureValues::zeros(total) else {
            return Ok(None);
        };
        io.phase(c"vocabulary_group");
        let skip = memory.as_ptr().align_offset(16);
        let (table, rest) = memory[skip..].split_at_mut(words);
        let sums = &mut rest.as_chunks_mut::<N>().0.as_chunks_mut::<BATCH>().0[0];
        let mut weight = vec![0.; D];
        let mut best = [const { Winner::new() }; N];
        // Test known hypotheses early. A later visit with an equal score
        // and a lower ID must still take precedence.
        for ((winner, query), &id) in best.iter_mut().zip(x.chunks_exact(D)).zip(&tokens[1..]) {
            if !mask.blocked(id, false) {
                self.row(io, id, &mut weight)?;
                winner.visit(id, dot(&weight, query));
            }
        }
        let mut refine =
            |io: &mut _, bounds: &[[f32; N]; BATCH], tile: &[u8], base: usize, rows: usize| {
                for (r, bound) in bounds[..rows].iter().enumerate() {
                    let id = base + r;
                    if mask.blocked(id, false)
                        || best[..count].iter().zip(bound).all(|(w, &b)| {
                            b < w.score || (b == w.score && w.id.is_none_or(|old| old <= id))
                        })
                    {
                        continue;
                    }
                    match self {
                        Self::Split { start, vocab } => {
                            read_row(io, start + (vocab * D) as u64, id, tile, rows, &mut weight)?
                        }
                        Self::Intervals(bins) => bins.refine(io, id, tile, rows, &mut weight)?,
                        Self::Dense(_) => unreachable!(),
                    }
                    for (winner, query) in best.iter_mut().zip(x.chunks_exact(D)) {
                        let value = dot(&weight, query);
                        if value > winner.score
                            || (value == winner.score && winner.id.is_some_and(|old| id < old))
                        {
                            winner.score = value;
                            winner.id = Some(id);
                        }
                    }
                }
                Ok(())
            };
        match self {
            Self::Dense(_) => unreachable!(),
            Self::Split { start, vocab } => {
                let products = table.as_chunks_mut::<4>().0.as_chunks_mut::<256>().0;
                // Prefixes with |w| >= 2 take the exact path. Their bit 6
                // selects one of two columns without losing the sign bit.
                for (pair, table) in products.iter_mut().enumerate() {
                    for (code, row) in table.iter_mut().enumerate() {
                        let d = pair * 2 + ((code >> 6) & 1);
                        for (dst, query) in row.iter_mut().zip(x.chunks_exact(D)) {
                            *dst = product_bound(query[d], code as u8 & !64);
                        }
                    }
                }
                visit_tiles::<D, _, _>(
                    io,
                    *start,
                    *vocab,
                    sums,
                    |bounds, tile, rows| {
                        let lanes = bounds[..rows].as_flattened_mut().as_chunks_mut::<4>().0;
                        nomi::quant::half_prefix_sums4(lanes, tile, products)
                            .expect("complete paired features");
                    },
                    &mut refine,
                )?;
            }
            Self::Intervals(bins) => {
                let products = table.as_chunks_mut::<N>().0.as_chunks_mut::<256>().0;
                bins.shared(io, x, products, sums, &mut refine)?
            }
        }
        Ok(Some(best.map(|w| w.id)))
    }
}

/// The profiling firmware accepts rows captured from the independent decoder.
/// A one-byte flag on each row controls OpenAI's first-step suppression.
#[cfg(feature = "classifier-bench")]
pub fn benchmark(io: &mut impl ModelIo, embedding: &Embedding, mask: &Mask) -> Result<(), Error> {
    const STRIDE: usize = 1 + D * 4;
    let size = io.len(1)?;
    if !(8 + STRIDE as u64..=8 + 224 * STRIDE as u64).contains(&size)
        || (size - 8) % STRIDE as u64 != 0
    {
        return Err(Error::Format);
    }
    let mut x = vec![0.; D];
    let mut ids = Vec::<u32>::new();
    for i in 0..(size - 8) / STRIDE as u64 {
        let offset = 8 + i * STRIDE as u64;
        let mut first = [0; 1];
        io.read(1, offset, &mut first)?;
        if first[0] > 1 {
            return Err(Error::Format);
        }
        io.read(1, offset + 1, bytemuck::cast_slice_mut(&mut x))?;
        ids.push(embedding.select(io, &x, mask, first[0] != 0)? as u32);
    }
    io.write(2, 0, bytemuck::cast_slice(&ids))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    pub(super) struct Memory(pub(super) Vec<u8>, pub(super) bool, pub(super) usize);
    impl ModelIo for Memory {
        fn largest_external_block(&self) -> usize {
            self.2
        }
        fn overlap_reads(&self) -> bool {
            self.1
        }
        fn len(&mut self, _: u32) -> Result<u64, Error> {
            Ok(self.0.len() as u64)
        }
        fn read(&mut self, _: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
            out.copy_from_slice(&self.0[offset as usize..][..out.len()]);
            Ok(())
        }
        fn read_model_stream(
            &mut self,
            offset: u64,
            out: &mut [u8],
            consume: &mut (dyn FnMut() + Send),
        ) -> Result<(), Error> {
            if self.1 {
                assert!(offset.is_multiple_of(512));
            }
            assert!(!out.is_empty());
            self.read_while(0, offset, out, consume)
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<(), Error> {
            Err(Error::Io)
        }
    }

    #[test]
    fn next_plane_prefix_can_span_the_last_short_tile() {
        // The only nonzero word is in the last tile. Exercise the case
        // where the full last tile fits in the first transfer's overhang.
        let mut x = [0.; D];
        x[D - 1] = 1.;
        for rows in [1, 128, 129, 130, 256, 257, 281] {
            let mask = Mask {
                always: vec![false; rows],
                first_only: [0, 1],
            };
            for start in [0, 1, 36, 108, 128, 511] {
                let mut io = Memory(vec![0u8; start + rows * D * 2], false, usize::MAX);
                io.0[start + rows * D - 1] = 0x3c;
                *io.0.last_mut().unwrap() = 1;
                for concurrent in [false, true] {
                    io.1 = concurrent;
                    let mut best = Winner::new();
                    select_split(&mut io, start as u64, &x, &mask, false, &mut best).unwrap();
                    assert_eq!(best.id, Some(rows - 1));
                    assert_eq!(best.score.to_bits(), widen(0x3c01));
                }
            }
        }
    }

    #[test]
    fn ordered_sums_include_the_short_last_group() {
        let table = core::array::from_fn(|i| (i as f32 - 103.) / 7.);
        for rows in 1..=BATCH {
            let mut expected = vec![0.; rows];
            let mut actual = core::array::from_fn::<_, 4, _>(|_| expected.clone());
            for k in 0..D {
                let ids: [u8; BATCH] = core::array::from_fn(|i| (k * 7 + i * 19) as u8);
                let p = &ids[..rows];
                for (sum, &v) in expected.iter_mut().zip(p) {
                    *sum += table[v as usize];
                }
                add_column::<1>(&mut actual[0], p, &table);
                add_column::<2>(&mut actual[1], p, &table);
                add_column::<4>(&mut actual[2], p, &table);
                add_column::<8>(&mut actual[3], p, &table);
            }
            for sums in &actual {
                for (a, b) in sums.iter().zip(&expected) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    #[test]
    fn bounds_enclose_half_range_for_both_signs() {
        for bits in 0..=u16::MAX {
            for q in [-17.125, -0., 0., f32::from_bits(1), 2.375, f32::MAX] {
                let bound = product_bound(q, (bits >> 8) as u8);
                let exact = q * f32::from_bits(widen(bits));
                assert!(bound.is_nan() || exact <= bound);
            }
        }
    }

    #[test]
    fn candidates_match_dense_with_ties_masks_and_special_values() {
        // Reuse both buffers and finish with a single, unpadded row.
        let rows = 2 * BATCH + 1;
        let mut words = vec![0u16; rows * D];
        for (r, row) in words.chunks_exact_mut(D).enumerate() {
            row[0] = if r % 2 == 0 {
                0xb000 + r as u16
            } else {
                0x3800 + r as u16
            };
            row[1] = if r < 130 { 1 } else { 0x8001 }; // Both signs of the smallest subnormal.
        }
        words[3 * D] = 0x7e01; // NaN must have the same effect as in the dense scan.
        words[7 * D] = 0x4311;
        words[180 * D] = 0x4311; // Equal across tile boundaries for a query with q[1]=0.
        words[220 * D] = 0x4400;
        let mut packed = Vec::new();
        for tile in words.chunks(BATCH * D) {
            for c in 0..D {
                packed.extend(tile.chunks_exact(D).map(|row| (row[c] >> 8) as u8));
            }
        }
        packed.extend(words.iter().map(|&v| v as u8));
        let mut io = Memory(packed, true, usize::MAX);
        let mut mask = Mask {
            always: vec![false; rows],
            first_only: [50256, 220],
        };
        for hide_tie in [false, true] {
            mask.always[7] = hide_tie;
            for first in [true, false] {
                for (a, b) in [
                    (1., 0.),
                    (-2., 1.),
                    (0., 1.),
                    (0., -1.),
                    (0., 0.),
                    (f32::NAN, 0.),
                    (f32::INFINITY, 0.),
                ] {
                    let mut x = vec![0.; D];
                    x[0] = a;
                    x[1] = b;
                    let mut expected = Winner::new();
                    for (id, w) in words.chunks_exact(D).enumerate() {
                        if mask.blocked(id, first) {
                            continue;
                        }
                        let score = w
                            .iter()
                            .zip(&x)
                            .map(|(v, q)| f32::from_bits(widen(*v)) * q)
                            .sum();
                        expected.visit(id, score);
                    }
                    let mut actual = Winner::new();
                    select_split(&mut io, 0, &x, &mask, first, &mut actual).unwrap();
                    assert_eq!(actual.id, expected.id);
                    assert_eq!(actual.score.to_bits(), expected.score.to_bits());
                }
            }
        }
    }
    #[test]
    fn shared_scan_matches_ordered_winners_including_earlier_ties() {
        let rows = 2 * BATCH + 1;
        let mut words = vec![0u16; D * rows];
        for (r, word) in words.chunks_exact_mut(D).enumerate() {
            for (i, v) in word.iter_mut().enumerate().skip(3) {
                *v = ((r * 1597 + i * 437) & 0xbfff) as u16;
            }
        }
        words[0] = 0x7e01;
        words[7 * D] = 0x3e00;
        words[180 * D] = 0x3e00;
        words[185 * D] = 0x4400;
        words[(rows - 1) * D + 2] = 0xc001;
        let mut bytes = vec![0; 511];
        for tile in words.chunks(BATCH * D) {
            for c in 0..D {
                bytes.extend(tile.chunks_exact(D).map(|row| (row[c] >> 8) as u8));
            }
        }
        bytes.extend(words.iter().map(|&v| v as u8));
        let mut io = Memory(bytes, true, usize::MAX);
        let embedding = Embedding::Split {
            start: 511,
            vocab: rows,
        };
        let mut mask = Mask {
            always: vec![false; rows],
            first_only: [180, 7],
        };
        mask.always[185] = true;
        let tokens = [7, 180, 256, 128];
        let mut x = vec![0.; 4 * D];
        x[0] = 1.;
        x[D + 2] = -1.;
        for (i, v) in x[3 * D..].iter_mut().enumerate() {
            *v = ((i * 7) % 31) as f32 * 0.015625 - 0.25;
        }
        for count in 2..=4 {
            let got = embedding
                .select_group::<4>(&mut io, &x[..count * D], &mask, &tokens[..count])
                .unwrap()
                .unwrap();
            assert_eq!(got[0], Some(7));
            assert_eq!(got[1], Some(rows - 1));
            for (i, query) in x.chunks_exact(D).enumerate().take(count) {
                let mut dense = Winner::new();
                for (id, row) in words.chunks_exact(D).enumerate() {
                    if mask.blocked(id, false) {
                        continue;
                    }
                    let score = row
                        .iter()
                        .zip(query)
                        .map(|(&h, &q)| f32::from_bits(widen(h)) * q)
                        .sum();
                    dense.visit(id, score);
                }
                assert_eq!(got[i], dense.id);
            }
            assert!(got[count..].iter().all(Option::is_none));
        }
        x[D] = f32::NAN;
        let invalid = embedding
            .select_group::<4>(&mut io, &x, &mask, &tokens)
            .unwrap()
            .unwrap();
        assert_eq!(invalid[0], Some(7));
        assert_eq!(invalid[1], None);
    }
}
