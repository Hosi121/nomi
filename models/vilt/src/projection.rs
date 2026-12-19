//! Stream FP32 rows. Only the caller reads the model. While a read is in
//! flight, the other core can project a prefix of the previous tile. Both
//! cores then share the remainder in whole kernel row groups.
use super::{Error, FeatureValues, Model, ModelIo, Result, conv, zeros};
use nomi::Image;

fn partition(dim: usize, positions: usize, group: usize) -> (usize, usize) {
    // A single core can process roughly this many positions per FP32
    // coefficient during a sequential SD read. Round to pairs of groups
    // so the remaining rows divide evenly between the two workers.
    let coverage = if cfg!(target_arch = "riscv32") {
        34
    } else {
        24
    };
    // A pair of 3072-wide S3 rows costs 24 KiB. Three pairs let a
    // worker cover one third of a 72-position projection during the read.
    let min_pairs = if cfg!(target_arch = "riscv32") || group > 1 {
        2
    } else {
        3
    };
    let pairs = (16_384 / dim / group / 2).max(min_pairs);
    let hidden = ((pairs * coverage + positions / 2) / positions).min(pairs);
    (pairs * 2 * group, hidden * 2 * group)
}

impl<I: ModelIo> Model<'_, I> {
    pub(super) fn linear(&mut self, x: &[f32], n: usize, out: usize) -> Result<FeatureValues> {
        let dim = x.len() / n;
        let bias = self.floats(out)?;
        let mut y = FeatureValues::zeros(out * n)?;
        let parallel = self.io.planes().parallelism(out, dim * n) > 1;
        let group = conv::pointwise_row_group(dim, n);
        let (rows, overlap) = partition(dim, n, group);
        // Try one contiguous pair of banks. A one-core build or fragmented
        // PSRAM keeps the original single-bank allocation and row count.
        let (mut storage, block, overlap) = if parallel
            && self.io.overlap_reads()
            && overlap > 0
            && out > rows
            && self.io.largest_external_block() >= 2 * rows * dim * 4
            && let Ok(pair) = zeros::<f32>(2 * rows * dim)
        {
            (pair, rows, overlap)
        } else {
            let wave = if parallel { 2 * group } else { group };
            let block = ((16_384 / dim / wave).max(1) * wave).min(out);
            (zeros(block * dim)?, block, 0)
        };
        let (mut weights, mut next) = storage.split_at_mut(block * dim);
        let base = self.take(dim * out)?;
        let offset = |row: usize| base + (row * dim * 4) as u64;
        self.io.read(0, base, bytemuck::cast_slice_mut(weights))?;
        for start in (0..out).step_by(block) {
            let rows = block.min(out - start);
            let after = start + rows;
            let count = block.min(out - after);
            let mut project = |first: usize, end: usize, ex: &dyn conv::PlaneExecutor| {
                if first == end {
                    return Ok(());
                }
                let shape = conv::Conv2d::new(
                    Image {
                        channels: dim,
                        height: 1,
                        width: n,
                    },
                    end - first,
                    [1, 1],
                    [1, 1],
                    [0, 0],
                    1,
                )
                .map_err(|_| Error::Shape)?;
                let range = start + first..start + end;
                conv::Layer::fp32(
                    shape,
                    &weights[first * dim..end * dim],
                    &bias[range.clone()],
                    false,
                )
                .and_then(|l| l.run_scheduled(x, &mut y[range.start * n..range.end * n], ex))
                .map_err(|_| Error::Shape)
            };
            if overlap > 0 && count > 0 {
                let mut status = Ok(());
                self.io.read_while(
                    0,
                    offset(after),
                    bytemuck::cast_slice_mut(&mut next[..count * dim]),
                    &mut || status = project(0, overlap, &conv::SerialPlanes),
                )?;
                status?;
                project(overlap, rows, self.io.planes())?;
                core::mem::swap(&mut weights, &mut next);
            } else {
                project(0, rows, self.io.planes())?;
                if count > 0 {
                    self.io.read(
                        0,
                        offset(after),
                        bytemuck::cast_slice_mut(&mut weights[..count * dim]),
                    )?;
                }
            }
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use conv::{PlaneExecutor, PlaneJob, SerialPlanes};

    struct Memory {
        bytes: Vec<u8>,
        offset: usize,
        pending: usize,
        fail: bool,
        can_overlap: bool,
        largest: usize,
    }

    impl PlaneExecutor for Memory {
        fn parallelism(&self, _: usize, _: usize) -> usize {
            2
        }
        fn for_each(
            &self,
            y: &mut [f32],
            plane: usize,
            cost: usize,
            cp: &mut dyn FnMut(),
            f: &PlaneJob<'_>,
        ) {
            SerialPlanes.for_each(y, plane, cost, cp, f)
        }
    }

    impl ModelIo for Memory {
        fn largest_external_block(&self) -> usize {
            self.largest
        }
        fn planes(&self) -> &dyn PlaneExecutor {
            self
        }
        fn len(&mut self, _: u32) -> Result<u64> {
            Ok(self.bytes.len() as u64)
        }
        fn read(&mut self, file: u32, at: u64, dst: &mut [u8]) -> Result<()> {
            assert_eq!((file, at), (0, self.offset as u64));
            dst.copy_from_slice(&self.bytes[self.offset..][..dst.len()]);
            self.offset += dst.len();
            Ok(())
        }
        fn overlap_reads(&self) -> bool {
            self.can_overlap
        }
        fn read_while(
            &mut self,
            file: u32,
            at: u64,
            dst: &mut [u8],
            f: &mut (dyn FnMut() + Send),
        ) -> Result<()> {
            self.pending += 1;
            f();
            if self.fail {
                return Err(Error::Io);
            }
            self.read(file, at, dst)
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
            unreachable!()
        }
    }

    #[test]
    fn each_core_gets_whole_groups_for_short_and_long_questions() {
        for dim in [768, 1536, 3072] {
            for n in 1..=320 {
                for group in [1, 4] {
                    let (rows, overlap) = partition(dim, n, group);
                    assert!(overlap <= rows);
                    assert!(overlap.is_multiple_of(group));
                    assert!((rows - overlap).is_multiple_of(2 * group));
                    assert!(rows * dim * 8 <= 384 * 1024);
                }
            }
        }
    }
    #[test]
    fn complete_and_partial_tiles_match_ordered_rows() {
        let dim = 768;
        let out = 43;
        for n in [2, 65] {
            let series = |len| {
                (0..len)
                    .map(|i| ((i * 13 % 61) as f32 - 18.) / 45.)
                    .collect::<Vec<_>>()
            };
            let model = series(out + out * dim);
            let x = series(dim * n);
            let mut io = Memory {
                bytes: bytemuck::cast_slice(&model).to_vec(),
                offset: 0,
                pending: 0,
                fail: false,
                can_overlap: true,
                largest: usize::MAX,
            };
            let end = io.bytes.len() as u64;
            let values = Model {
                io: &mut io,
                offset: 0,
                end,
            }
            .linear(&x, n, out)
            .unwrap();
            assert_eq!(io.offset, io.bytes.len());
            assert_eq!(io.pending, 2);
            for (i, w) in model[out..].chunks_exact(dim).enumerate() {
                for j in 0..n {
                    let s = w
                        .iter()
                        .zip(x[j..].iter().step_by(n))
                        .fold(model[i], |s, (a, b)| s + *a * *b);
                    assert_eq!(s.to_bits(), values[i * n + j].to_bits());
                }
            }
            io.offset = 0;
            io.fail = true;
            assert!(matches!(
                Model {
                    io: &mut io,
                    offset: 0,
                    end
                }
                .linear(&x, n, out),
                Err(Error::Io)
            ));
            assert_eq!(io.pending, 3);

            for (can_overlap, largest) in [(true, 64 * 1024), (false, usize::MAX)] {
                io.can_overlap = can_overlap;
                io.offset = 0;
                io.largest = largest;
                let compact = Model {
                    io: &mut io,
                    offset: 0,
                    end,
                }
                .linear(&x, n, out)
                .unwrap();
                assert_eq!(io.pending, 3);
                assert_eq!(io.offset, io.bytes.len());
                assert!(
                    values
                        .iter()
                        .zip(compact.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }
}
