//! Read the language checkpoint inside the SmolVLM archive. Reuse the final
//! weight rows on subsequent tokens when the decoder has spare PSRAM.
use super::{ModelIo, Vec};
use core::{cell::Cell, ffi::CStr, ops::Range};
use nomi::stream::{ReadAt, read_cached_tail};

struct ModelBytes<'a, I>(&'a mut I);

impl<I: ModelIo> ReadAt for ModelBytes<'_, I> {
    fn read_at(&mut self, at: u64, dst: &mut [u8]) -> core::result::Result<(), nomi::Error> {
        self.0.read(0, at, dst).map_err(|_| nomi::Error::ReadFailed)
    }
}

pub(super) struct Section<'a, I> {
    io: &'a mut I,
    pending_phase: &'a Cell<Option<&'static CStr>>,
    parallel: bool,
    start: u64,
    end: u64,
    keep: usize,
    tail: Vec<u8>,
}

impl<'a, I: ModelIo> Section<'a, I> {
    pub(super) fn new(
        io: &'a mut I,
        region: Range<u64>,
        pending_phase: &'a Cell<Option<&'static CStr>>,
        parallel: bool,
        limit: usize,
    ) -> Self {
        // Leave the original 8 MiB for the decoder and runtime services.
        // Never cache the header or retain weights for a one-token request.
        let keep = if limit > 1 && region.end - region.start > 24 << 20 {
            io.external_ram_bytes()
                .min(32 << 20)
                .saturating_sub(8 << 20)
        } else {
            0
        };
        Self {
            io,
            pending_phase,
            parallel,
            start: region.start,
            end: region.end,
            keep,
            tail: Vec::new(),
        }
    }
}

impl<I: ModelIo> ReadAt for Section<'_, I> {
    fn projection_executor(&self) -> Option<&dyn nomi::conv::PlaneExecutor> {
        self.parallel.then(|| self.io.planes())
    }

    fn resident_tail(&self) -> Option<(&[u8], &dyn nomi::conv::PlaneExecutor)> {
        (self.parallel
            && self.keep > 0
            && self.tail.len() == self.keep
            && self.pending_phase.get().is_none())
        .then(|| (self.tail.as_slice(), self.io.planes()))
    }

    fn overlap_reads(&self) -> bool {
        self.parallel && self.io.overlap_reads()
    }

    fn read_while(
        &mut self,
        offset: u64,
        dest: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> core::result::Result<(), nomi::Error> {
        let stored = self.end - self.start - self.keep as u64;
        if self.pending_phase.get().is_none()
            && offset <= stored
            && dest.len() as u64 <= stored - offset
        {
            return self
                .io
                .read_while(0, self.start + offset, dest, consume)
                .map_err(|_| nomi::Error::ReadFailed);
        }
        // A phase change, partial or cached row still goes through read_at.
        consume();
        self.read_at(offset, dest)
    }

    fn read_at(&mut self, off: u64, dst: &mut [u8]) -> core::result::Result<(), nomi::Error> {
        if let Some(phase) = self.pending_phase.take() {
            self.io.phase(phase);
        }
        let at = self.start.checked_add(off).ok_or(nomi::Error::ReadFailed)?;
        if at > self.end || dst.len() as u64 > self.end - at {
            return Err(nomi::Error::ReadFailed);
        }
        if self.keep == 0 {
            return ModelBytes(self.io).read_at(at, dst);
        }
        if self.tail.len() == self.keep {
            return read_cached_tail(&mut ModelBytes(self.io), self.end, &self.tail, at, dst);
        }
        // Fill the cache from successful, ordinary reads. A gap or an early
        // classifier exit cannot expose unwritten bytes or trigger extra I/O.
        ModelBytes(self.io).read_at(at, dst)?;
        let next = self.end - (self.keep - self.tail.len()) as u64;
        if at <= next && next - at < dst.len() as u64 {
            // The decoder arena and prompt scratch are already live by now.
            if self.tail.is_empty()
                && (self.io.largest_external_block() < self.keep
                    || self.tail.try_reserve_exact(self.keep).is_err())
            {
                self.keep = 0;
            } else {
                self.tail.extend_from_slice(&dst[(next - at) as usize..]);
            }
        }
        Ok(())
    }
}

#[test]
fn weight_tail_requires_complete_reads_and_space_for_the_whole_range() {
    use super::{Error, Result};

    struct Io {
        bytes: usize,
        largest: usize,
        fail: bool,
    }

    impl ModelIo for Io {
        fn largest_external_block(&self) -> usize {
            self.largest
        }
        fn read(&mut self, file: u32, at: u64, dst: &mut [u8]) -> Result<()> {
            assert_eq!(file, 0);
            if core::mem::take(&mut self.fail) {
                return Err(Error::Io);
            }
            self.bytes += dst.len();
            for (j, byte) in dst.iter_mut().enumerate() {
                *byte = (at + j as u64) as u8;
            }
            Ok(())
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
            unreachable!()
        }
        fn len(&mut self, _: u32) -> Result<u64> {
            unreachable!()
        }
    }

    let start = (1u64 << 33) + 3;
    for largest in [0, 7, 8] {
        let mut s = Section {
            io: &mut Io {
                bytes: 0,
                largest,
                fail: true,
            },
            start,
            end: start + 16,
            pending_phase: &Cell::new(None),
            parallel: false,
            keep: 8,
            tail: Vec::new(),
        };
        let mut dst = [0; 6];
        assert!(s.read_at(7, &mut dst).is_err());
        assert!(s.tail.is_empty());
        s.read_at(10, &mut dst).unwrap();
        assert!(s.tail.is_empty());
        s.read_at(5, &mut dst).unwrap();
        assert_eq!(dst, [8, 9, 10, 11, 12, 13]);
        s.read_at(10, &mut dst).unwrap();
        assert_eq!(s.io.bytes, 18);
        assert_eq!(s.tail.len(), if largest == 8 { 8 } else { 0 });
        s.read_at(6, &mut dst).unwrap();
        assert_eq!(dst, [9, 10, 11, 12, 13, 14]);
        s.read_at(10, &mut dst).unwrap();
        assert_eq!(dst, [13, 14, 15, 16, 17, 18]);
        assert!(s.read_at(11, &mut dst).is_err());
        assert_eq!(s.io.bytes, if largest == 8 { 20 } else { 30 });
    }
}
