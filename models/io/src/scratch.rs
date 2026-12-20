//! Keep complete temporary files in PSRAM when the model can bound their size.
use crate::{CACHE_FILE, Error, ModelIo};
use alloc::vec::Vec;

const FIRST: u32 = 3;

/// Private, initially empty scratch files starting at file 3. Each positive
/// limit reserves a whole file if it fits alongside the model's working set.
/// Zero limits, tight budgets and failed reservations leave that file on SD.
/// No file changes backing store after the first operation.
pub struct Scratch<'a, I, const N: usize> {
    io: &'a mut I,
    files: [(Vec<u8>, usize); N],
    remaining: usize,
}

impl<'a, I: ModelIo, const N: usize> Scratch<'a, I, N> {
    pub fn new(io: &'a mut I, working_bytes: usize, limits: [usize; N]) -> Self {
        const { assert!(N <= (CACHE_FILE - FIRST) as usize) }
        let mut remaining = io.external_ram_bytes();
        let files = limits.map(|limit| {
            let mut bytes = Vec::new();
            if limit > 0
                && limit <= remaining.saturating_sub(working_bytes)
                && bytes.try_reserve_exact(limit).is_ok()
            {
                remaining -= limit;
                (bytes, limit)
            } else {
                (bytes, 0)
            }
        });
        Self {
            io,
            files,
            remaining,
        }
    }

    fn resident(&mut self, file: u32) -> Option<&mut (Vec<u8>, usize)> {
        let index = file.checked_sub(FIRST)? as usize;
        self.files.get_mut(index).filter(|(_, limit)| *limit != 0)
    }
}

impl<I: ModelIo, const N: usize> ModelIo for Scratch<'_, I, N> {
    fn resident_bytes(&self, file: u32) -> Option<&[u8]> {
        let index = file.checked_sub(FIRST)? as usize;
        let (bytes, limit) = self.files.get(index)?;
        (*limit != 0).then_some(bytes)
    }

    fn overlap_reads(&self) -> bool {
        self.io.overlap_reads()
    }

    fn phase(&mut self, name: &'static core::ffi::CStr) {
        self.io.phase(name);
    }

    fn planes(&self) -> &dyn nomi::conv::PlaneExecutor {
        self.io.planes()
    }

    fn external_ram_bytes(&self) -> usize {
        self.remaining
    }

    fn largest_external_block(&self) -> usize {
        self.remaining.min(self.io.largest_external_block())
    }

    fn len(&mut self, file: u32) -> Result<u64, Error> {
        match self.resident(file) {
            Some((bytes, _)) => Ok(bytes.len() as u64),
            None => self.io.len(file),
        }
    }

    fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        let Some((bytes, _)) = self.resident(file) else {
            return self.io.read(file, offset, out);
        };
        let start = usize::try_from(offset).map_err(|_| Error::Io)?;
        let src = bytes
            .get(start..)
            .and_then(|tail| tail.get(..out.len()))
            .ok_or(Error::Io)?;
        out.copy_from_slice(src);
        Ok(())
    }

    fn read_while(
        &mut self,
        file: u32,
        offset: u64,
        out: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        if self.resident(file).is_none() {
            return self.io.read_while(file, offset, out, consume);
        }
        consume();
        self.read(file, offset, out)
    }

    fn read_staged_while(
        &mut self,
        file: u32,
        offset: u64,
        out: &mut [u8],
        prefix: usize,
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        if self.resident(file).is_none() {
            return self
                .io
                .read_staged_while(file, offset, out, prefix, consume);
        }
        self.read_while(file, offset, out, consume)
    }

    fn read_model_stream(
        &mut self,
        offset: u64,
        out: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        self.io.read_model_stream(offset, out, consume)
    }

    fn write(&mut self, file: u32, offset: u64, data: &[u8]) -> Result<(), Error> {
        let Some((bytes, limit)) = self.resident(file) else {
            return self.io.write(file, offset, data);
        };
        let start = usize::try_from(offset).map_err(|_| Error::Io)?;
        let end = start
            .checked_add(data.len())
            .filter(|&end| end <= *limit)
            .ok_or(Error::Io)?;
        if data.is_empty() {
            return Ok(());
        }
        if end > bytes.len() {
            bytes.resize(end, 0);
        }
        bytes[start..end].copy_from_slice(data);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    struct Stub {
        ram: usize,
        file: u32,
        phase: &'static core::ffi::CStr,
    }
    impl ModelIo for Stub {
        fn phase(&mut self, name: &'static core::ffi::CStr) {
            self.phase = name;
        }
        fn external_ram_bytes(&self) -> usize {
            self.ram
        }
        fn len(&mut self, file: u32) -> Result<u64, Error> {
            Ok(100 + u64::from(file))
        }
        fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
            out.fill((offset + u64::from(file)) as u8);
            Ok(())
        }
        fn read_while(
            &mut self,
            file: u32,
            offset: u64,
            out: &mut [u8],
            consume: &mut (dyn FnMut() + Send),
        ) -> Result<(), Error> {
            self.file = file;
            consume();
            self.read(file, offset, out)
        }
        fn read_staged_while(
            &mut self,
            file: u32,
            offset: u64,
            out: &mut [u8],
            prefix: usize,
            consume: &mut (dyn FnMut() + Send),
        ) -> Result<(), Error> {
            assert_eq!(prefix, 4096);
            self.phase = c"staged";
            self.read_while(file, offset, out, consume)
        }

        fn read_model_stream(
            &mut self,
            offset: u64,
            out: &mut [u8],
            consume: &mut (dyn FnMut() + Send),
        ) -> Result<(), Error> {
            self.phase = c"stream";
            self.read_while(0, offset, out, consume)
        }
        fn write(&mut self, file: u32, _: u64, _: &[u8]) -> Result<(), Error> {
            self.file = file;
            Ok(())
        }
    }

    #[test]
    fn staged_reads_only_reach_backing_files_and_join_errors() {
        let mut source = Stub {
            ram: 16,
            file: 99,
            phase: c"",
        };
        let mut io = Scratch::new(&mut source, 8, [8]);
        io.write(3, 0, &[9]).unwrap();
        let mut done = 0;
        let mut out = [0];
        io.read_staged_while(4, 7, &mut out, 4096, &mut || done += 1)
            .unwrap();
        assert_eq!(out, [11]);
        assert_eq!(io.io.phase, c"staged");
        io.read_staged_while(3, 0, &mut out, 0, &mut || done += 1)
            .unwrap();
        assert_eq!(out, [9]);
        assert_eq!(
            io.read_staged_while(3, 1, &mut out, usize::MAX, &mut || done += 1),
            Err(Error::Io)
        );
        assert_eq!(done, 3);
        assert_eq!(source.file, 4);
    }

    #[test]
    fn overlapped_reads_dispatch_once_and_keep_private_files_local() {
        let mut source = Stub {
            ram: 16,
            file: 99,
            phase: c"",
        };
        let mut io = Scratch::new(&mut source, 8, [8]);
        io.write(3, 0, &[9]).unwrap();
        let mut done = 0;
        let mut out = [0];
        io.read_while(0, 5, &mut out, &mut || done += 1).unwrap();
        assert_eq!(out, [5]);
        io.read_while(3, 0, &mut out, &mut || done += 1).unwrap();
        assert_eq!(out, [9]);
        assert_eq!(
            io.read_while(3, 1, &mut out, &mut || done += 1),
            Err(Error::Io)
        );
        assert_eq!(done, 3);
        assert_eq!(io.io.file, 0);
        io.read_model_stream(19, &mut out, &mut || done += 1)
            .unwrap();
        assert_eq!(out, [19]);
        assert_eq!(done, 4);
        assert_eq!(source.phase, c"stream");
        assert_eq!(source.file, 0);
    }

    #[test]
    fn entire_files_fit_independently_without_charging_the_working_set() {
        let mut source = Stub {
            ram: 128,
            file: 0,
            phase: c"",
        };
        let mut io = Scratch::new(&mut source, 112, [12, 8, 4]);
        assert_eq!(io.external_ram_bytes(), 112);
        assert_eq!(io.len(3), Ok(0));
        assert_eq!(io.len(4), Ok(104));
        assert_eq!(io.len(5), Ok(0));
        assert_eq!(io.resident_bytes(3), Some(&[][..]));
        for file in [0, 1, 2, 4, 6, CACHE_FILE] {
            assert_eq!(io.resident_bytes(file), None);
            let mut x = [0; 2];
            io.read(file, 7, &mut x).unwrap();
            assert_eq!(x, [7 + file as u8; 2]);
        }
        io.write(4, 0, &[1]).unwrap();
        io.write(5, 0, &[2; 4]).unwrap();
        assert_eq!(io.resident_bytes(5), Some(&[2; 4][..]));
        io.phase(c"attention");
        assert_eq!(source.file, 4);
        assert_eq!(source.phase, c"attention");
    }

    #[test]
    fn sparse_writes_preserve_neighbors_and_never_spill_partial_state() {
        let mut source = Stub {
            ram: 1024,
            file: 0,
            phase: c"",
        };
        let mut io = Scratch::new(&mut source, 0, [0, 7]);
        assert_eq!(io.len(3), Ok(103));
        io.write(4, 6, &[]).unwrap();
        assert_eq!(io.len(4), Ok(0));
        io.write(4, 4, &[1, 2, 3]).unwrap();
        io.write(4, 3, &[5, 6]).unwrap();
        assert_eq!(io.len(4), Ok(7));
        for at in [7, u64::MAX] {
            assert_eq!(io.write(4, at, &[9]), Err(Error::Io));
            assert_eq!(io.read(4, at, &mut [0]), Err(Error::Io));
        }
        let mut x = vec![9; 7];
        io.read(4, 0, &mut x).unwrap();
        assert_eq!(x, [0, 0, 0, 5, 6, 2, 3]);
        assert_eq!(io.resident_bytes(4), Some(x.as_slice()));
        assert_eq!(source.file, 0);
    }

    #[test]
    fn excessive_reservations_fall_back_before_any_writes() {
        let mut source = Stub {
            ram: usize::MAX,
            file: 0,
            phase: c"",
        };
        let mut io = Scratch::new(&mut source, 0, [usize::MAX, 8]);
        assert_eq!(io.external_ram_bytes(), usize::MAX - 8);
        assert_eq!(io.resident_bytes(3), None);
        assert_eq!(io.len(3), Ok(103));
        assert_eq!(io.len(4), Ok(0));
        let mut io = Scratch::new(&mut source, usize::MAX, [1]);
        assert_eq!(io.len(3), Ok(103));
    }
}
