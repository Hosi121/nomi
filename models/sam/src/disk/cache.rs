//! Keep a prefix of each short-lived scanline file in spare PSRAM.
//! The disk planner already accounts for overlapping tensor lifetimes,
//! including joins that remain live through the consuming convolution.
use super::{Bands, CONV, Error, ModelIo, Record, Slot, Vec};

const FILE: u32 = 3;

// Peak filter bank, input/output bands and scanline staging for disk_op.
// A fused prototype head has different buffers. End all cache lifetimes
// before that head and before assembling the final masks.
fn working(id: usize, plan: &[Record], maps: &[Slot]) -> usize {
    let slot = maps[id];
    if slot.joined.is_some() {
        return 0;
    }
    if slot.disk.base == slot.end {
        return usize::MAX;
    }
    let op = plan[id - 1];
    let [code, src, _, _, kernel, ..] = op;
    let out = slot.disk.image;
    let bands = Bands::new(op, maps, out);
    let bank = if code == CONV {
        let k = kernel as usize;
        let channels = maps[src as usize].disk.image.channels;
        (channels * k * k + 2).saturating_mul(out.channels)
    } else {
        0
    };
    bank.saturating_add(bands.input + bands.output + bands.staging)
        .saturating_mul(4)
}

struct Entry {
    id: usize,
    end: usize,
    base: u64,
    limit: usize,
    data: Vec<u8>,
}

pub(super) struct Cache<'a, I> {
    io: &'a mut I,
    live: Vec<Entry>,
}

impl<'a, I: ModelIo> Cache<'a, I> {
    pub(super) fn new(io: &'a mut I) -> Self {
        Self {
            io,
            live: Vec::new(),
        }
    }

    pub(super) fn begin(&mut self, id: usize, plan: &[Record], maps: &[Slot]) {
        self.live.retain(|item| item.end >= id);
        let slot = maps[id];
        if slot.end == slot.disk.base || slot.last_use >= maps.len() {
            return;
        }
        let working = (id..=slot.last_use)
            .map(|i| working(i, plan, maps))
            .max()
            .unwrap_or(usize::MAX);
        // Reserve space for the graph, allocation overhead and transient
        // growth of the staging buffers. Use only whole scanlines.
        let used: usize = self.live.iter().map(|entry| entry.limit).sum();
        let available = self
            .io
            .external_ram_bytes()
            .saturating_sub(1 << 20)
            .saturating_sub(working)
            .saturating_sub(used)
            .min(self.io.largest_external_block());
        let row = slot.disk.image.width * slot.disk.image.channels * 4;
        let limit = available.min((slot.end - slot.disk.base) as usize) / row * row;
        let mut data = Vec::new();
        if limit >= 4096
            && self.live.try_reserve(1).is_ok()
            && data.try_reserve_exact(limit).is_ok()
        {
            self.live.push(Entry {
                id,
                end: slot.last_use,
                base: slot.disk.base,
                limit,
                data,
            });
        }
    }

    // Fragmentation can still deny a later bank. Publish only complete
    // inputs. The caller restarts the interrupted output from its first row.
    pub(super) fn spill(&mut self, id: usize) -> Result<(), Error> {
        if self.live.is_empty() {
            return Err(Error::Memory);
        }
        for entry in self.live.drain(..) {
            if entry.id != id {
                if entry.data.len() != entry.limit {
                    return Err(Error::Io);
                }
                self.io.write(FILE, entry.base, &entry.data)?;
            }
        }
        Ok(())
    }

    fn at(&mut self, offset: u64) -> Option<(&mut Entry, usize)> {
        self.live.iter_mut().find_map(|e| {
            let start = offset.checked_sub(e.base)?;
            (start < e.limit as u64).then_some((e, start as usize))
        })
    }
}

impl<I: ModelIo> ModelIo for Cache<'_, I> {
    fn external_ram_bytes(&self) -> usize {
        self.io.external_ram_bytes()
    }
    fn largest_external_block(&self) -> usize {
        self.io.largest_external_block()
    }
    fn overlap_reads(&self) -> bool {
        self.io.overlap_reads()
    }
    fn phase(&mut self, name: &'static core::ffi::CStr) {
        self.io.phase(name)
    }
    fn planes(&self) -> &dyn nomi::conv::PlaneExecutor {
        self.io.planes()
    }
    fn len(&mut self, file: u32) -> Result<u64, Error> {
        self.io.len(file)
    }
    fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        if file == FILE
            && let Some((e, start)) = self.at(offset)
        {
            let n = out.len().min(e.limit - start);
            out[..n].copy_from_slice(e.data.get(start..start + n).ok_or(Error::Io)?);
            if n == out.len() {
                return Ok(());
            }
            return self.io.read(file, offset + n as u64, &mut out[n..]);
        }
        self.io.read(file, offset, out)
    }
    fn read_while(
        &mut self,
        file: u32,
        offset: u64,
        out: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        if file == FILE {
            consume();
            self.read(file, offset, out)
        } else {
            self.io.read_while(file, offset, out, consume)
        }
    }
    fn write(&mut self, file: u32, offset: u64, src: &[u8]) -> Result<(), Error> {
        if file == FILE
            && let Some((e, start)) = self.at(offset)
        {
            if start != e.data.len() {
                return Err(Error::Io);
            }
            let n = src.len().min(e.limit - start);
            e.data.extend_from_slice(&src[..n]);
            if n == src.len() {
                return Ok(());
            }
            return self.io.write(file, offset + n as u64, &src[n..]);
        }
        self.io.write(file, offset, src)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Image, layout};
    use super::*;
    use alloc::vec;

    struct Storage {
        bytes: Vec<u8>,
        limit: usize,
        writes: usize,
        reads: usize,
    }
    impl ModelIo for Storage {
        fn external_ram_bytes(&self) -> usize {
            8 << 20
        }
        fn largest_external_block(&self) -> usize {
            self.limit
        }
        fn len(&mut self, _: u32) -> Result<u64, Error> {
            Ok(self.bytes.len() as u64)
        }
        fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
            assert_eq!(file, FILE);
            self.reads += out.len();
            out.copy_from_slice(&self.bytes[offset as usize..][..out.len()]);
            Ok(())
        }
        fn write(&mut self, file: u32, offset: u64, input: &[u8]) -> Result<(), Error> {
            assert_eq!(file, FILE);
            self.writes += input.len();
            self.bytes[offset as usize..][..input.len()].copy_from_slice(input);
            Ok(())
        }
    }

    fn fixture(limit: usize) -> (Storage, [Record; 4], Vec<Slot>) {
        let image = Image {
            width: 32,
            height: 32,
            channels: 4,
        };
        let ops = core::array::from_fn(|i| [CONV, i as u32, 0, 4, 1, 1, 0, 0]);
        let maps = layout(image, &ops, &[4; 10]).unwrap();
        let io = Storage {
            bytes: vec![0; 65536],
            limit,
            reads: 0,
            writes: 0,
        };
        (io, ops, maps)
    }

    #[test]
    fn split_bands_read_back_from_ram_and_sd_and_release_reused_offsets() {
        for (limit, kept) in [(0, 0), (5119, 4608), (65536, 16384)] {
            let (mut io, ops, maps) = fixture(limit);
            let mut cache = Cache::new(&mut io);
            for i in 1..=4 {
                cache.begin(i, &ops, &maps);
                let bytes: Vec<u8> = (0..16384).map(|b| (b + i) as u8).collect();
                let base = maps[i].disk.base;
                for (j, block) in bytes.chunks(4096).enumerate() {
                    cache.write(FILE, base + (j * 4096) as u64, block).unwrap();
                }
                let mut read = vec![0; bytes.len()];
                for j in (0..4).rev() {
                    let off = j * 4096;
                    cache
                        .read(FILE, base + off as u64, &mut read[off..off + 4096])
                        .unwrap();
                }
                assert_eq!(read, bytes);
                assert!(cache.live.iter().all(|e| e.end >= i));
            }
            assert_eq!(io.writes, 4 * 16384 - 3 * kept);
            assert_eq!(io.reads, io.writes);
        }
    }

    #[test]
    fn pressure_spills_only_finished_sources_and_retries_the_current_result() {
        let (mut io, ops, maps) = fixture(8192);
        let mut cache = Cache::new(&mut io);
        cache.begin(1, &ops, &maps);
        let src = maps[1].disk.base;
        let dst = maps[2].disk.base;
        let mut out = vec![0; 16384];
        assert_eq!(cache.read(FILE, src, &mut out), Err(Error::Io));
        cache.write(FILE, src, &[7; 16384]).unwrap();
        cache.begin(2, &ops, &maps);
        cache.write(FILE, dst, &[9; 4096]).unwrap();
        cache.spill(2).unwrap();
        assert_eq!(cache.io.writes, 16384);
        cache.read(FILE, src, &mut out).unwrap();
        assert_eq!(out, [7; 16384]);
        cache.write(FILE, dst, &[11; 16384]).unwrap();
        cache.read(FILE, dst, &mut out).unwrap();
        assert_eq!(out, [11; 16384]);
        assert_eq!(cache.spill(2), Err(Error::Memory));
    }
}
