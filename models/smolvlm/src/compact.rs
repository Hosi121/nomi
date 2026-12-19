//! Random access to the optional lossless BF16 archive. The window contains
//! 16 KiB of logical data. All other model files retain their original offsets.
use super::{Error, ModelIo, Result, zeros};
use alloc::vec::Vec;
use core::ffi::CStr;
use nomi::conv::PlaneExecutor;

const MAGIC: &[u8; 8] = b"NOMIBF01";
const BLOCK: usize = 128;
const BLOCKS: usize = 128;
const PAGE: usize = BLOCK * BLOCKS;
const PACKED: usize = BLOCK * 3 / 4;
const WINDOW: usize = 128;

pub(super) struct ModelFile<'a, I> {
    io: &'a mut I,
    packed: Option<Pages>,
}

struct Pages {
    logical: u64,
    physical: u64,
    data_at: u64,
    pages: usize,
    directory: Vec<u32>,
    directory_first: Option<usize>,
    page: Vec<u32>,
    addresses: [u16; BLOCKS],
    loaded: Option<usize>,
}

impl Pages {
    fn new(logical: u64, physical: u64) -> Result<Self> {
        let pages = usize::try_from(logical.div_ceil(PAGE as u64)).map_err(|_| Error::Format)?;
        let data_at = 16 + 4 * (pages as u64 + 1);
        if logical < 24 || data_at >= physical || physical - data_at > u64::from(u32::MAX) {
            return Err(Error::Format);
        }
        Ok(Self {
            logical,
            physical,
            data_at,
            pages,
            directory: zeros(WINDOW + 1)?,
            directory_first: None,
            page: zeros((PAGE + BLOCKS) / 4)?,
            addresses: [0; BLOCKS],
            loaded: None,
        })
    }

    fn load(&mut self, io: &mut impl ModelIo, page: usize) -> Result<()> {
        if self.loaded == Some(page) {
            return Ok(());
        }
        let first = page / WINDOW * WINDOW;
        if self.directory_first != Some(first) {
            self.directory_first = None;
            let count = (self.pages - first).min(WINDOW) + 1;
            io.read(
                0,
                16 + 4 * first as u64,
                bytemuck::cast_slice_mut(&mut self.directory[..count]),
            )?;
            if (first == 0 && self.directory[0] != 0)
                || (first + count - 1 == self.pages
                    && u64::from(u32::from_le(self.directory[count - 1]))
                        != self.physical - self.data_at)
            {
                return Err(Error::Format);
            }
            self.directory_first = Some(first);
        }
        let index = page - first;
        let a = u64::from(u32::from_le(self.directory[index])) + self.data_at;
        let b = u64::from(u32::from_le(self.directory[index + 1])) + self.data_at;
        let size =
            usize::try_from(b.checked_sub(a).ok_or(Error::Format)?).map_err(|_| Error::Format)?;
        let raw: &mut [u8] = bytemuck::cast_slice_mut(&mut self.page);
        if b > self.physical || size < BLOCKS || size > raw.len() {
            return Err(Error::Format);
        }
        self.loaded = None;
        io.read(0, a, &mut raw[..size])?;
        let mut offset = BLOCKS;
        for (address, &base) in self.addresses.iter_mut().zip(&raw[..BLOCKS]) {
            *address = offset as u16;
            offset += match base {
                0..=120 => PACKED,
                255 => BLOCK,
                _ => return Err(Error::Format),
            };
        }
        if offset != size {
            return Err(Error::Format);
        }
        self.loaded = Some(page);
        Ok(())
    }

    fn read(&mut self, io: &mut impl ModelIo, mut at: u64, mut out: &mut [u8]) -> Result<()> {
        if at > self.logical || out.len() as u64 > self.logical - at {
            return Err(Error::Format);
        }
        while !out.is_empty() {
            let page = (at / PAGE as u64) as usize;
            self.load(io, page)?;
            let raw: &[u8] = bytemuck::cast_slice(&self.page);
            let mut local = (at % PAGE as u64) as usize;
            let count = out.len().min(PAGE - local);
            let (mut dest, rest) = out.split_at_mut(count);
            while !dest.is_empty() {
                let block = local / BLOCK;
                let inside = local % BLOCK;
                let start = usize::from(self.addresses[block]);
                let width = (BLOCK - inside).min(dest.len());
                let (dst, next) = dest.split_at_mut(width);
                if raw[block] == 255 {
                    dst.copy_from_slice(&raw[start + inside..][..width]);
                } else {
                    let packed = &raw[start..start + PACKED];
                    if let Ok(words) = bytemuck::try_from_bytes_mut::<[u32; BLOCK / 4]>(dst) {
                        expand(raw[block], packed, words);
                    } else {
                        let mut words = [0u32; BLOCK / 4];
                        expand(raw[block], packed, &mut words);
                        let bytes: &[u8] = bytemuck::cast_slice(&words);
                        dst.copy_from_slice(&bytes[inside..][..width]);
                    }
                }
                local += width;
                dest = next;
            }
            at += count as u64;
            out = rest;
        }
        Ok(())
    }
}

// Two high bytes, already positioned in their little-endian output words.
const HIGH_PAIR: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let pair = i as u32;
        table[i] =
            ((pair & 7) << 8) | ((pair & 8) << 12) | ((pair & 0x70) << 20) | ((pair & 0x80) << 24);
        i += 1;
    }
    table
};

fn expand(base: u8, packed: &[u8], dest: &mut [u32; BLOCK / 4]) {
    let (low, high) = packed.split_at(BLOCK / 2);
    let base = u32::from(base) * 0x0100_0100;
    for ((dst, &[a, b]), &code) in dest.iter_mut().zip(low.as_chunks::<2>().0).zip(high) {
        let bits = (HIGH_PAIR[usize::from(code)] + base) | u32::from(a) | (u32::from(b) << 16);
        *dst = bits.to_le();
    }
}

impl<'a, I: ModelIo> ModelFile<'a, I> {
    pub(super) fn open(io: &'a mut I, header: &mut [u8; 24]) -> Result<Self> {
        let packed = if &header[..8] == MAGIC {
            let logical = u64::from_le_bytes(header[8..16].try_into().unwrap());
            let mut pages = Pages::new(logical, io.len(0)?)?;
            pages.read(io, 0, header)?;
            Some(pages)
        } else {
            None
        };
        Ok(Self { io, packed })
    }
}

impl<I: ModelIo> ModelIo for ModelFile<'_, I> {
    fn phase(&mut self, name: &'static CStr) {
        self.io.phase(name);
    }

    fn external_ram_bytes(&self) -> usize {
        self.io.external_ram_bytes()
    }

    fn largest_external_block(&self) -> usize {
        self.io.largest_external_block()
    }

    fn planes(&self) -> &dyn PlaneExecutor {
        self.io.planes()
    }

    fn overlap_reads(&self) -> bool {
        self.packed.is_none() && self.io.overlap_reads()
    }

    fn read_while(
        &mut self,
        file: u32,
        offset: u64,
        dst: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<()> {
        if file == 0 && self.packed.is_some() {
            consume();
            self.read(file, offset, dst)
        } else {
            self.io.read_while(file, offset, dst, consume)
        }
    }

    fn read(&mut self, file: u32, offset: u64, dst: &mut [u8]) -> Result<()> {
        if file == 0
            && let Some(pages) = &mut self.packed
        {
            return pages.read(self.io, offset, dst);
        }
        self.io.read(file, offset, dst)
    }

    fn len(&mut self, file: u32) -> Result<u64> {
        if file == 0
            && let Some(pages) = &self.packed
        {
            return Ok(pages.logical);
        }
        self.io.len(file)
    }

    fn write(&mut self, file: u32, offset: u64, data: &[u8]) -> Result<()> {
        if file == 0 {
            return Err(Error::Io);
        }
        self.io.write(file, offset, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    struct Memory(Vec<u8>, usize);
    impl ModelIo for Memory {
        fn overlap_reads(&self) -> bool {
            true
        }
        fn read_while(
            &mut self,
            file: u32,
            offset: u64,
            dst: &mut [u8],
            consume: &mut (dyn FnMut() + Send),
        ) -> Result<()> {
            assert_eq!(file, 0);
            self.1 += 1;
            consume();
            self.read(file, offset, dst)
        }
        fn len(&mut self, _: u32) -> Result<u64> {
            Ok(self.0.len() as u64)
        }
        fn read(&mut self, _: u32, offset: u64, dest: &mut [u8]) -> Result<()> {
            let offset = offset as usize;
            dest.copy_from_slice(self.0.get(offset..offset + dest.len()).ok_or(Error::Io)?);
            Ok(())
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
            Err(Error::Io)
        }
    }

    #[test]
    fn plain_weights_forward_parallel_reads_and_failures() {
        let mut memory = Memory((0..24).collect(), 0);
        let mut store = ModelFile::open(&mut memory, &mut [0; 24]).unwrap();
        assert!(store.overlap_reads());
        let mut calls = 0;
        let mut data = [0; 3];
        store
            .read_while(0, 8, &mut data, &mut || calls += 1)
            .unwrap();
        assert_eq!(data, [8, 9, 10]);
        assert_eq!(
            store.read_while(0, 22, &mut data, &mut || calls += 1),
            Err(Error::Io)
        );
        assert_eq!(calls, 2);
        assert_eq!(store.io.1, 2);
    }

    // Mix verbatim and packed blocks. Give every nibble and every byte
    // position a distinct value, including sign changes and short reads.
    fn page(seed: u8) -> (Vec<u8>, Vec<u8>) {
        let mut disk = vec![0; BLOCKS];
        let mut plain = Vec::new();
        for b in 0..BLOCKS {
            let base = (b as u8 + seed) % 121;
            if b % 3 == 1 {
                disk[b] = 255;
                for i in 0..BLOCK {
                    let v = (i as u8).wrapping_mul(13).wrapping_add(seed);
                    disk.push(v);
                    plain.push(v);
                }
            } else {
                disk[b] = base;
                for i in 0..64 {
                    let low = (i as u8).wrapping_mul(17).wrapping_add(seed);
                    disk.push(low);
                    let code = (i + b) as u8 & 15;
                    plain.extend_from_slice(&[low, (base + (code & 7)) | ((code & 8) << 4)]);
                }
                for i in (0..64).step_by(2) {
                    disk.push(((i + b) as u8 & 15) | (((i + b + 1) as u8 & 15) << 4));
                }
            }
        }
        (disk, plain)
    }

    #[test]
    fn random_reads_cross_blocks_pages_and_directory_windows() {
        let (first, left) = page(1);
        let (last, right) = page(7);
        let count = WINDOW + 1;
        let len = count * PAGE - 13;
        let mut content = Vec::from(*MAGIC);
        content.extend_from_slice(&(len as u64).to_le_bytes());
        for i in 0..=count {
            content.extend_from_slice(&((i * first.len()) as u32).to_le_bytes());
        }
        for _ in 0..WINDOW {
            content.extend_from_slice(&first);
        }
        content.extend_from_slice(&last);
        let mut src = Memory(content, 0);
        let mut header = [0; 24];
        src.read(0, 0, &mut header).unwrap();
        let mut store = ModelFile::open(&mut src, &mut header).unwrap();
        assert_eq!(header.as_slice(), &left[..24]);
        assert!(!store.overlap_reads());
        let mut data = [0; 20];
        let mut called = 0;
        store
            .read_while(0, 120, &mut data, &mut || called += 1)
            .unwrap();
        assert_eq!(data, left[120..140]);
        assert_eq!(called, 1);
        assert_eq!(store.io.1, 0);
        for (at, n) in [
            (1, 3),
            (121, 268),
            (PAGE - 5, 140),
            (WINDOW * PAGE - 9, 399),
            (0, 264),
            (len - 29, 29),
            (len, 0),
        ] {
            let mut dest = vec![0; n];
            store.read(0, at as u64, &mut dest).unwrap();
            for (j, got) in dest.iter().enumerate() {
                let source = if at + j < WINDOW * PAGE {
                    &left
                } else {
                    &right
                };
                assert_eq!(*got, source[(at + j) % PAGE]);
            }
        }
        assert_eq!(store.read(0, len as u64, &mut [0]), Err(Error::Format));
    }

    #[test]
    fn rejects_invalid_directory_and_block_headers() {
        let (page, _) = page(5);
        let mut bytes = Vec::from(*MAGIC);
        bytes.extend_from_slice(&(PAGE as u64).to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&(page.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&page);
        for (at, value) in [(16, 1), (20, 1), (24, 121), (24, 255)] {
            let mut src = Memory(bytes.clone(), 0);
            src.0[at] = value;
            let mut header = [0; 24];
            src.read(0, 0, &mut header).unwrap();
            assert!(matches!(
                ModelFile::open(&mut src, &mut header),
                Err(Error::Format)
            ));
        }
    }
}
