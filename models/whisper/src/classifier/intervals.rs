//! Search over a six-bit signed interval and a ten-bit remainder. Each
//! original binary16 encoding is recovered by integer addition.
use super::{BATCH, D, Error, Mask, ModelIo, Winner, dot, visit_tiles, widen};
use crate::archive::Archive;
use alloc::vec;

const GROUPS: usize = D / 4;
const ROW: usize = GROUPS * 3;
type Table = [[f32; 64]; 4];

pub(crate) struct Intervals {
    start: u64,
    vocab: usize,
    edges: [u16; 33],
}

#[inline]
fn word(p: &[u8; 3]) -> usize {
    usize::from(p[0]) | (usize::from(p[1]) << 8) | (usize::from(p[2]) << 16)
}

#[inline]
fn add(sum: &mut f32, row: usize, table: &Table) {
    for (i, column) in table.iter().enumerate() {
        *sum += column[(row >> (i * 6)) & 63];
    }
}

#[inline(never)]
fn accumulate(sums: &mut [f32], packed: &[u8], tables: &[Table]) {
    let n = sums.len();
    sums.fill(0.);
    for (codes, table) in packed.chunks_exact(3 * n).zip(tables) {
        #[cfg(any(target_arch = "xtensa", test))]
        if let Ok(abcs) = bytemuck::try_cast_slice::<_, [u32; 3]>(codes) {
            for (dst, &[a, b, c]) in sums.as_chunks_mut::<4>().0.iter_mut().zip(abcs) {
                let [a, b, c] = [a as usize, b as usize, c as usize];
                add(&mut dst[0], a, table);
                add(&mut dst[1], (a >> 24) | (b << 8), table);
                add(&mut dst[2], (b >> 16) | (c << 16), table);
                add(&mut dst[3], c >> 8, table);
            }
            continue;
        }
        if n.is_multiple_of(4) {
            for (dst, chunk) in sums
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(codes.as_chunks::<12>().0)
            {
                for (d, group) in dst.iter_mut().zip(chunk.as_chunks::<3>().0) {
                    add(d, word(group), table);
                }
            }
            continue;
        }
        for (dst, code) in sums.iter_mut().zip(codes.as_chunks::<3>().0) {
            add(dst, word(code), table);
        }
    }
}

impl Intervals {
    pub(super) fn open(
        archive: &Archive,
        io: &mut impl ModelIo,
        vocab: usize,
    ) -> Result<Self, Error> {
        let start = archive.region("decoder.token_embedding.weight")?.0;
        let (offset, len) = archive.region("decoder.token_embedding.intervals")?;
        let mut edges = [0u16; 33];
        if len != 2 * edges.len() {
            return Err(Error::Format);
        }
        io.read(0, offset, bytemuck::cast_slice_mut(&mut edges))?;
        if edges[0] != 0
            || edges[32] > 0x4000
            || !edges.windows(2).all(|r| r[1] > r[0] && r[1] - r[0] <= 1024)
        {
            return Err(Error::Format);
        }
        Ok(Self {
            start,
            vocab,
            edges,
        })
    }

    fn product(&self, q: f32, code: usize) -> f32 {
        if !q.is_finite() {
            return f32::NAN;
        }
        let j = code & 31;
        let negative = code >= 32;
        let end = if negative == q.is_sign_negative() {
            self.edges[j + 1] - 1
        } else {
            self.edges[j]
        };
        q * f32::from_bits(widen(end | (u16::from(negative) << 15)))
    }

    pub(super) fn refine(
        &self,
        io: &mut impl ModelIo,
        id: usize,
        codes: &[u8],
        rows: usize,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let mut bytes = [[0u8; 5]; GROUPS];
        io.read(
            0,
            self.start + (self.vocab * ROW + id * 5 * GROUPS) as u64,
            bytes.as_flattened_mut(),
        )?;
        for ((g, lo), dst) in codes
            .chunks_exact(rows * 3)
            .zip(&bytes)
            .zip(out.chunks_exact_mut(4))
        {
            let code = word(&g.as_chunks::<3>().0[id % BATCH]);
            for (j, dst) in dst.iter_mut().enumerate() {
                let index = (code >> (j * 6)) & 63;
                let rem = u16::from(lo[j]) | (u16::from((lo[4] >> (2 * j)) & 3) << 8);
                let mag = self.edges[index & 31] + rem;
                if mag >= self.edges[(index & 31) + 1] {
                    return Err(Error::Format);
                }
                *dst = f32::from_bits(widen(mag | (((index >> 5) as u16) << 15)));
            }
        }
        Ok(())
    }

    pub(super) fn row(
        &self,
        io: &mut impl ModelIo,
        id: usize,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let base = id / BATCH * BATCH;
        let rows = (self.vocab - base).min(BATCH);
        let mut codes = vec![0; rows * ROW];
        io.read(0, self.start + (base * ROW) as u64, &mut codes)?;
        self.refine(io, id, &codes, rows, out)
    }

    pub(super) fn shared<I: ModelIo, const N: usize>(
        &self,
        io: &mut I,
        x: &[f32],
        products: &mut [[[f32; N]; 256]],
        bounds: &mut [[f32; N]; BATCH],
        visit: impl FnMut(&mut I, &[[f32; N]; BATCH], &[u8], usize, usize) -> Result<(), Error>,
    ) -> Result<(), Error> {
        // One table for four adjacent features, with a query vector
        // per code. Each lane visits features in the scalar dot order.
        for (g, table) in products.iter_mut().enumerate() {
            for (offset, row) in table.iter_mut().enumerate() {
                let dim = g * 4 + offset / 64;
                for (dst, query) in row.iter_mut().zip(x.chunks_exact(D)) {
                    *dst = self.product(query[dim], offset & 63);
                }
            }
        }
        visit_tiles::<ROW, _, _>(
            io,
            self.start,
            self.vocab,
            bounds,
            |bounds, tile, rows| {
                nomi::quant::interval_sums(&mut bounds[..rows], tile, products)
                    .expect("complete four-feature columns");
            },
            visit,
        )
    }

    pub(super) fn select(
        &self,
        io: &mut impl ModelIo,
        x: &[f32],
        mask: &Mask,
        first: bool,
        best: &mut Winner,
    ) -> Result<(), Error> {
        let mut tables = vec![[[0f32; 64]; 4]; GROUPS];
        for (table, qs) in tables.iter_mut().zip(x.chunks_exact(4)) {
            for (column, &q) in table.iter_mut().zip(qs) {
                for (code, p) in column.iter_mut().enumerate() {
                    *p = self.product(q, code);
                }
            }
        }
        let mut weight = vec![0.; D];
        visit_tiles::<ROW, _, _>(
            io,
            self.start,
            self.vocab,
            &mut [0.; BATCH],
            |sums, tile, rows| accumulate(&mut sums[..rows], tile, &tables),
            |io, sums, tile, base, rows| {
                for (r, &bound) in sums[..rows].iter().enumerate() {
                    let id = base + r;
                    if mask.blocked(id, first) || bound <= best.score {
                        continue;
                    }
                    self.refine(io, id, tile, rows, &mut weight)?;
                    best.visit(id, dot(&weight, x));
                }
                Ok(())
            },
        )
    }
}
#[cfg(test)]
mod tests {
    use super::super::{Embedding, tests::Memory};
    use super::*;

    fn image(words: &[u16]) -> Memory {
        const BEGIN: usize = 12 + 2 * 72;
        let mut bytes = b"NWHISP04".to_vec();
        bytes.extend(2u32.to_le_bytes());
        let mut entry = |name: &[u8], start: usize, len: usize| {
            bytes.extend(name);
            bytes.resize(bytes.len() + 64 - name.len(), 0);
            bytes.extend((start as u32).to_le_bytes());
            bytes.extend((len as u32).to_le_bytes());
        };
        entry(b"decoder.token_embedding.weight", BEGIN, words.len() * 2);
        entry(
            b"decoder.token_embedding.intervals",
            BEGIN + words.len() * 2,
            66,
        );
        for tile in words.chunks(BATCH * D) {
            for g in 0..GROUPS {
                for row in tile.chunks_exact(D) {
                    let mut packed = 0u32;
                    for (j, &word) in row[4 * g..][..4].iter().enumerate() {
                        let index = ((word >> 9) & 31) | ((word >> 15) << 5);
                        packed |= (index as u32) << (6 * j);
                    }
                    bytes.extend(&packed.to_le_bytes()[..3]);
                }
            }
        }
        for group in words.chunks_exact(4) {
            let mut high = 0u8;
            for (j, &word) in group.iter().enumerate() {
                bytes.push(word as u8);
                high |= (((word >> 8) & 1) as u8) << (2 * j);
            }
            bytes.push(high);
        }
        for i in 0..=32u16 {
            bytes.extend((i * 512).to_le_bytes());
        }
        Memory(bytes, true, usize::MAX)
    }

    #[test]
    fn reject_nonmonotone_wide_and_out_of_range_codes() {
        let mut io = image(&[0; D]);
        let n = io.0.len();
        for edge in [0u16, 1024, 1025] {
            io.0[n - 64..n - 62].copy_from_slice(&edge.to_le_bytes());
            let archive = Archive::open(&mut io).unwrap();
            assert!(matches!(
                Embedding::open(&archive, &mut io, 1),
                Err(Error::Format)
            ));
        }
        io.0[n - 64..n - 62].copy_from_slice(&512u16.to_le_bytes());
        let archive = Archive::open(&mut io).unwrap();
        let embedding = Embedding::open(&archive, &mut io, 1).unwrap();
        io.0[12 + 2 * 72 + ROW + 4] = 2;
        assert!(matches!(
            embedding.row(&mut io, 0, &mut [0.; D]),
            Err(Error::Format)
        ));
    }

    #[test]
    fn every_sign_and_bin_encloses_the_original_product() {
        let bins = Intervals {
            start: 0,
            vocab: 1,
            edges: core::array::from_fn(|i| (512 * i) as u16),
        };
        for code in 0..64 {
            for q in [0., -0., 3.125, -0.875, f32::MAX, f32::INFINITY, f32::NAN] {
                let b = bins.product(q, code);
                for lo in 0..512 {
                    let mag = (code & 31) * 512 + lo;
                    let bits = mag | ((code >> 5) << 15);
                    assert!(b.is_nan() || f32::from_bits(widen(bits as u16)) * q <= b);
                }
            }
        }
    }

    #[test]
    fn odd_tail_masks_ties_and_shared_queries_match_dense() {
        let n = BATCH * 2 + 1;
        let mut words: alloc::vec::Vec<u16> =
            (0..n * D).map(|i| ((i * 1433) & 0xbfff) as u16).collect();
        for row in words.chunks_exact_mut(D) {
            row[0] = 0x8000;
            row[1] = 0;
        }
        words[3 * D] = 0x3e00;
        words[5 * D] = 0x3f00;
        words[131 * D] = 0x3e00;
        words[(n - 1) * D + 1] = 0xbfff;
        let mut io = image(&words);
        let archive = Archive::open(&mut io).unwrap();
        let embedding = Embedding::open(&archive, &mut io, n).unwrap();
        let mut mask = Mask {
            always: vec![false; n],
            first_only: [3, 0],
        };
        mask.always[5] = true;
        let mut queries = vec![0.; 8 * D];
        queries[0] = 1.;
        queries[D + 1] = -1.;
        for (j, x) in queries[2 * D..].iter_mut().enumerate() {
            *x = ((j % 31) as f32 - 15.) / 11.;
        }
        let mut best = [const { Winner::new() }; 8];
        for (id, row) in words.chunks_exact(D).enumerate() {
            let mut w = [0.; D];
            embedding.row(&mut io, id, &mut w).unwrap();
            for (&raw, &actual) in row.iter().zip(&w) {
                assert_eq!(widen(raw), actual.to_bits());
            }
            if !mask.blocked(id, false) {
                for (winner, query) in best.iter_mut().zip(queries.chunks_exact(D)) {
                    winner.visit(id, dot(&w, query));
                }
            }
        }
        assert_eq!(best[0].id, Some(3));
        assert_eq!(best[1].id, Some(n - 1));
        let tokens = [9, 131, n - 1, 5];
        for overlap in [false, true] {
            io.1 = overlap;
            assert_eq!(
                embedding
                    .select(&mut io, &queries[..D], &mask, true)
                    .unwrap(),
                131
            );
            for (winner, query) in best.iter().zip(queries.chunks_exact(D)) {
                assert_eq!(
                    embedding.select(&mut io, query, &mask, false).ok(),
                    winner.id
                );
            }
            let hints = [9, 131, n - 1, 5, n - 1, 2, 131, 6];
            for (free, expected) in [(0, 0), (640 << 10, 4), (1 << 20, 8)] {
                io.2 = free;
                let mut winners = [None; 8];
                let count = embedding
                    .scan(&mut io, &queries, &mask, &hints, &mut winners)
                    .unwrap();
                assert_eq!(count, expected);
                for (lane, id) in winners.into_iter().enumerate() {
                    assert_eq!(id, if lane < count { best[lane].id } else { None });
                }
            }
            for count in 2..=4 {
                let ids = embedding
                    .select_group::<4>(&mut io, &queries[..count * D], &mask, &tokens[..count])
                    .unwrap()
                    .unwrap();
                for (lane, &id) in ids.iter().enumerate() {
                    assert_eq!(id, if lane < count { best[lane].id } else { None });
                }
            }
        }
    }
}
