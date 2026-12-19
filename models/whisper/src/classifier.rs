//! Exact greedy classification. The split layout stores the same binary16
//! weights in two byte planes and reads low bytes only for potential winners.
use alloc::vec;
use alloc::vec::Vec;
use nomi_model_io::{Error, ModelIo, binary16::widen};

use crate::{
    D,
    archive::{Archive, Tensor},
};

const BATCH: usize = 128;

pub enum Embedding {
    Dense(Tensor),
    Split { start: u64, vocab: usize },
}

struct Winner {
    score: f32,
    id: Option<usize>,
}

impl Winner {
    fn new() -> Self {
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
    pub fn open(archive: &Archive, vocab: usize) -> Result<Self, Error> {
        const EMBEDDING: &str = "decoder.token_embedding.weight";
        let dense = archive.tensor(EMBEDDING, vocab * D)?;
        Ok(if archive.split_embedding {
            Self::Split {
                start: archive.region(EMBEDDING)?.0,
                vocab,
            }
        } else {
            Self::Dense(dense)
        })
    }

    pub fn row(&self, io: &mut impl ModelIo, id: usize, out: &mut [f32]) -> Result<(), Error> {
        match self {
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
    // File reads stay on the caller. Only the ordered sums for the previous
    // tile are sent to the worker. Exact candidates are still visited by ID.
    let mut high = vec![0; BATCH * D];
    let mut next = vec![0; BATCH * D];
    io.read(0, start, &mut high[..vocab.min(BATCH) * D])?;
    let mut bounds = [0.; BATCH];
    let mut weight = vec![0.; D];
    for base in (0..vocab).step_by(BATCH) {
        let rows = BATCH.min(vocab - base);
        let tile = &high[..rows * D];
        let sums = &mut bounds[..rows];
        let mut accumulate = || {
            sums.fill(0.);
            for (plane, table) in tile.chunks_exact(rows).zip(products.chunks_exact(256)) {
                for (sum, &prefix) in sums.iter_mut().zip(plane) {
                    *sum += table[prefix as usize];
                }
            }
        };
        let after = base + rows;
        if after < vocab {
            io.read_while(
                0,
                start + (after * D) as u64,
                &mut next[..BATCH.min(vocab - after) * D],
                &mut accumulate,
            )?;
        } else {
            accumulate();
        }
        for (r, &bound) in sums.iter().enumerate() {
            let id = base + r;
            // NaN bounds must fall through to the exact evaluation.
            if mask.blocked(id, first) || bound <= best.score {
                continue;
            }
            read_row(io, start + (vocab * D) as u64, id, tile, rows, &mut weight)?;
            best.visit(id, dot(&weight, x));
        }
        core::mem::swap(&mut high, &mut next);
    }
    Ok(())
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

    struct Memory(Vec<u8>);
    impl ModelIo for Memory {
        fn len(&mut self, _: u32) -> Result<u64, Error> {
            Ok(self.0.len() as u64)
        }
        fn read(&mut self, _: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
            out.copy_from_slice(&self.0[offset as usize..][..out.len()]);
            Ok(())
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<(), Error> {
            Err(Error::Io)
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
        let mut io = Memory(packed);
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
}
