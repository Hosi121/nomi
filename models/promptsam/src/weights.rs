//! Retain a bounded prefix of the decoder's immutable FP32 weights.
//! Reads outside the prefix still go to the original model file.
use super::{Error, ModelIo, Result, Vec};
use core::ops::Range;

#[derive(Default)]
pub(super) struct Weights {
    start: u64,
    limit: usize,
    ready: Vec<f32>,
}

impl Weights {
    pub fn reserve(start: u64, end: u64, budget: usize) -> Result<Self> {
        let words = end.checked_sub(start).ok_or(Error::Format)? / 4;
        let limit = (budget / 4).min(usize::try_from(words).unwrap_or(usize::MAX));
        let mut ready = Vec::new();
        ready.try_reserve_exact(limit).map_err(|_| Error::Memory)?;
        Ok(Self {
            start,
            limit,
            ready,
        })
    }

    pub fn bytes(&self) -> usize {
        self.limit * 4
    }

    fn range(&self, at: u64, count: usize) -> Option<Range<usize>> {
        let bytes = at.checked_sub(self.start)?;
        if !bytes.is_multiple_of(4) {
            return None;
        }
        let first = usize::try_from(bytes / 4).ok()?;
        Some(first..first.checked_add(count)?)
    }

    /// Tile users can borrow the retained filter directly.
    pub fn tile<'a>(
        &'a mut self,
        io: &mut impl ModelIo,
        at: u64,
        buf: &'a mut [f32],
    ) -> Result<&'a [f32]> {
        if self.limit == 0 {
            io.read(0, at, bytemuck::cast_slice_mut(buf))?;
            return Ok(buf);
        }
        if let Some(range) = self.range(at, buf.len())
            && range.end <= self.ready.len()
        {
            return Ok(&self.ready[range]);
        }
        self.read(io, at, buf)?;
        Ok(buf)
    }

    pub fn read(&mut self, io: &mut impl ModelIo, at: u64, out: &mut [f32]) -> Result<()> {
        if self.limit == 0 {
            return io.read(0, at, bytemuck::cast_slice_mut(out));
        }
        let Some(range) = self
            .range(at, out.len())
            .filter(|r| r.start <= self.ready.len() && r.start < self.limit)
        else {
            return io.read(0, at, bytemuck::cast_slice_mut(out));
        };
        // A budget boundary or a new microbatch can split the original tile.
        // Publish additional words only after the entire read succeeds.
        let n = self.ready.len().min(range.end) - range.start;
        out[..n].copy_from_slice(&self.ready[range.start..range.start + n]);
        if n < out.len() {
            io.read(
                0,
                at.checked_add(4 * n as u64).ok_or(Error::Format)?,
                bytemuck::cast_slice_mut(&mut out[n..]),
            )?;
            let take = self.limit.min(range.end) - range.start;
            self.ready.extend_from_slice(&out[n..take]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct File {
        reads: Vec<(u64, usize)>,
        fail: bool,
    }

    impl ModelIo for File {
        fn len(&mut self, _file: u32) -> Result<u64> {
            Ok(1024)
        }
        fn read(&mut self, file: u32, at: u64, out: &mut [u8]) -> Result<()> {
            assert_eq!(file, 0);
            self.reads.push((at, out.len()));
            if self.fail {
                out.fill(0xff);
                return Err(Error::Io);
            }
            for (i, v) in bytemuck::cast_slice_mut::<_, f32>(out)
                .iter_mut()
                .enumerate()
            {
                *v = (at / 4) as f32 + i as f32;
            }
            Ok(())
        }
        fn write(&mut self, _file: u32, _offset: u64, _data: &[u8]) -> Result<()> {
            Err(Error::Io)
        }
    }

    #[test]
    fn prefix_handles_changed_tiles_gaps_and_read_retries() {
        let mut io = File::default();
        let mut weights = Weights::reserve(12, 128, 21).unwrap();
        assert_eq!(weights.bytes(), 20);
        let mut values = [0.; 4];
        // A nonsequential read must never mark skipped weights as ready.
        weights.read(&mut io, 20, &mut values[..2]).unwrap();
        weights.read(&mut io, 12, &mut values[..2]).unwrap();
        io.fail = true;
        assert_eq!(weights.read(&mut io, 16, &mut values), Err(Error::Io));
        io.fail = false;
        assert_eq!(
            weights.tile(&mut io, 16, &mut values).unwrap(),
            &[4., 5., 6., 7.]
        );
        let ptr = values.as_ptr();
        let first = weights.tile(&mut io, 12, &mut values).unwrap();
        assert_ne!(first.as_ptr(), ptr);
        assert_eq!(first, &[3., 4., 5., 6.]);
        weights.read(&mut io, 24, &mut values).unwrap();
        assert_eq!(values, [6., 7., 8., 9.]);
        assert_eq!(io.reads, [(20, 8), (12, 8), (20, 12), (20, 12), (32, 8)]);
        assert_eq!(weights.ready.len(), 5);
        assert_eq!(Weights::reserve(12, 20, usize::MAX).unwrap().bytes(), 8);
        assert!(Weights::reserve(20, 12, 0).is_err());
    }
}
