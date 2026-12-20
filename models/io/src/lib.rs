//! Random access to model, input, output and optional scratch files on an SD card.
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;
use alloc::vec::Vec;

pub mod bands;
pub mod binary16;
mod scratch;
pub use scratch::Scratch;

/// Optional read-only features produced by an earlier image encode.
pub const CACHE_FILE: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Io,
    Format,
    Shape,
    Memory,
}

// Request aligned storage directly on Xtensa. Advancing into a larger
// FP32 allocation can put an exact multiple into the next heap size class.
// A u128 holds four floats and accepts all bit patterns in both views.
#[cfg(target_arch = "xtensa")]
type Block = u128;
#[cfg(target_arch = "xtensa")]
const _: () = assert!(align_of::<Block>() == 16);
#[cfg(not(target_arch = "xtensa"))]
type Block = f32;
const LANES: usize = size_of::<Block>() / size_of::<f32>();

/// Aligned CHW storage. Only the requested number of elements are exposed.
#[derive(Default)]
pub struct FeatureValues {
    buffer: Vec<Block>,
    len: usize,
}

impl FeatureValues {
    /// Discard trailing values while retaining the aligned allocation.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
        self.buffer.truncate(self.len.div_ceil(LANES));
    }

    /// Requested allocation including alignment slack, before allocator overhead.
    pub fn allocation_bytes(len: usize) -> Result<usize, Error> {
        len.div_ceil(LANES)
            .checked_mul(size_of::<Block>())
            .ok_or(Error::Shape)
    }

    pub fn zeros(len: usize) -> Result<Self, Error> {
        let capacity = Self::allocation_bytes(len)? / size_of::<Block>();
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(capacity)
            .map_err(|_| Error::Memory)?;
        buffer.resize(capacity, Block::default());
        Ok(Self { buffer, len })
    }
}

impl core::ops::Deref for FeatureValues {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &bytemuck::cast_slice(&self.buffer)[..self.len]
    }
}

impl core::ops::DerefMut for FeatureValues {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut bytemuck::cast_slice_mut(&mut self.buffer)[..self.len]
    }
}

#[test]
fn features_expose_only_the_requested_lanes() {
    for n in 0..=17 {
        let mut a = FeatureValues::zeros(n).unwrap();
        assert_eq!(a.as_ptr().align_offset(align_of::<Block>()), 0);
        assert_eq!(a.len(), n);
        assert!(a.iter().all(|v| v.to_bits() == 0));
        assert_eq!(
            FeatureValues::allocation_bytes(n),
            Ok(n.next_multiple_of(LANES) * 4)
        );
        for (i, v) in a.iter_mut().enumerate() {
            *v = f32::from_bits(0xff80_0000 + i as u32);
        }
        a.truncate(n + 1);
        assert_eq!(a.len(), n);
        for len in (0..n).rev() {
            a.truncate(len);
            assert_eq!(a.len(), len);
            for (i, v) in a.iter().enumerate() {
                assert_eq!(v.to_bits(), 0xff80_0000 + i as u32);
            }
        }
    }
    assert_eq!(
        FeatureValues::allocation_bytes(usize::MAX),
        Err(Error::Shape)
    );
}

pub trait ModelIo {
    /// Host-only observation point for replay fixtures. The slice is borrowed
    /// until this call returns. Ordinary model runners retain no activations.
    #[cfg(not(target_os = "none"))]
    fn observe_f32(&self, _name: &'static str, _values: &[f32]) -> Result<(), Error> {
        Ok(())
    }

    /// Attribute subsequent model work to this stage until the next mark.
    fn phase(&mut self, _name: &'static core::ffi::CStr) {}

    /// External RAM capacity used for choosing between resident and SD-backed activations.
    /// Allocation remains fallible on each plan.
    fn external_ram_bytes(&self) -> usize {
        usize::MAX
    }

    /// Current largest free span for deciding whether to keep optional
    /// intermediates. Hosts without a device heap use the plan budget.
    fn largest_external_block(&self) -> usize {
        self.external_ram_bytes()
    }

    /// Compute workers only access borrowed memory. File I/O stays on the caller.
    fn planes(&self) -> &dyn nomi::conv::PlaneExecutor {
        &nomi::conv::SerialPlanes
    }

    fn len(&mut self, file: u32) -> Result<u64, Error>;
    fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<(), Error>;

    /// Borrow the current contents of a resident file while no writes
    /// can run. Readers may fall back to copying for alignment or storage.
    fn resident_bytes(&self, _file: u32) -> Option<&[u8]> {
        None
    }

    /// Whether reads from the model can run concurrently with arithmetic.
    /// A wrapper that decodes or caches bytes can keep the serial default.
    fn overlap_reads(&self) -> bool {
        false
    }

    /// Read the next tile on the caller while consuming the preceding one.
    /// Run `consume` exactly once and join it before returning, even on I/O
    /// failure. The serial implementation needs no worker.
    fn read_while(
        &mut self,
        file: u32,
        offset: u64,
        out: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        consume();
        self.read(file, offset, out)
    }

    /// Like [`Self::read_while`], with a hint for storage that can stage
    /// part of the read in fast memory. The first `prefix` bytes can overlap
    /// the preceding tile's computation. Always fill the whole output, even
    /// when the hint is zero, exceeds the output length or is ignored.
    fn read_staged_while(
        &mut self,
        file: u32,
        offset: u64,
        out: &mut [u8],
        _prefix: usize,
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        self.read_while(file, offset, out, consume)
    }

    /// Read a sequence of model tiles interleaved with random lookups.
    /// An implementation can keep a second cursor for these tiles. The
    /// offset is always absolute. The callback contract is the same as
    /// for [`ModelIo::read_while`] on file zero.
    fn read_model_stream(
        &mut self,
        offset: u64,
        out: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        self.read_while(0, offset, out, consume)
    }

    fn write(&mut self, file: u32, offset: u64, data: &[u8]) -> Result<(), Error>;
}

#[cfg(feature = "std")]
pub mod host {
    use super::{CACHE_FILE, Error, ModelIo};
    use std::{
        collections::BTreeMap,
        fs::{self, File, OpenOptions},
        io::{ErrorKind, Read, Seek, SeekFrom, Write},
        path::{Path, PathBuf},
        sync::atomic::{AtomicUsize, Ordering},
    };

    #[derive(Clone, Copy, Default)]
    pub struct FileStats {
        pub read_bytes: u64,
        pub written_bytes: u64,
        pub read_calls: u64,
        pub write_calls: u64,
        pub written_extent: u64,
    }

    pub struct Files {
        dir: PathBuf,
        temp: PathBuf,
        files: BTreeMap<u32, File>,
        external_ram: usize,
        stats: [FileStats; CACHE_FILE as usize + 1],
    }

    impl Files {
        /// Logical transfers through the model interface, before filesystem buffering.
        pub fn stats(&self) -> &[FileStats] {
            &self.stats
        }

        fn open(&mut self, id: u32) -> Result<&mut File, Error> {
            if let std::collections::btree_map::Entry::Vacant(entry) = self.files.entry(id) {
                let name = match id {
                    0 => "model.bin".into(),
                    1 => "input.bin".into(),
                    2 => "output.bin".into(),
                    CACHE_FILE => "cache.bin".into(),
                    n @ 3..=7 => format!("tmp{n}.bin"),
                    _ => return Err(Error::Io),
                };
                let writable = (2..CACHE_FILE).contains(&id);
                entry.insert(
                    OpenOptions::new()
                        .read(true)
                        .write(writable)
                        .create(writable)
                        .truncate(writable)
                        .open(if writable { &self.temp } else { &self.dir }.join(name))
                        .map_err(|_| Error::Io)?,
                );
            }
            Ok(self.files.get_mut(&id).unwrap())
        }
    }

    impl ModelIo for Files {
        fn external_ram_bytes(&self) -> usize {
            self.external_ram
        }

        fn len(&mut self, id: u32) -> Result<u64, Error> {
            self.open(id)?
                .metadata()
                .map(|m| m.len())
                .map_err(|_| Error::Io)
        }

        fn read(&mut self, id: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
            let file = self.open(id)?;
            file.seek(SeekFrom::Start(offset))
                .and_then(|_| file.read_exact(out))
                .map_err(|_| Error::Io)?;
            let stat = &mut self.stats[id as usize];
            stat.read_bytes += out.len() as u64;
            stat.read_calls += 1;
            Ok(())
        }

        fn write(&mut self, id: u32, offset: u64, data: &[u8]) -> Result<(), Error> {
            if !(2..CACHE_FILE).contains(&id) {
                return Err(Error::Io);
            }
            let file = self.open(id)?;
            file.seek(SeekFrom::Start(offset))
                .and_then(|_| file.write_all(data))
                .map_err(|_| Error::Io)?;
            let stat = &mut self.stats[id as usize];
            stat.written_bytes += data.len() as u64;
            stat.write_calls += 1;
            stat.written_extent = stat.written_extent.max(offset + data.len() as u64);
            Ok(())
        }
    }

    struct RunDirectory(PathBuf);

    impl RunDirectory {
        fn new(parent: &Path) -> Result<Self, Error> {
            static SERIAL: AtomicUsize = AtomicUsize::new(0);
            loop {
                let id = SERIAL.fetch_add(1, Ordering::Relaxed);
                let path = parent.join(format!(".nomi-run-{}-{id}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Ok(Self(path)),
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                    Err(_) => return Err(Error::Io),
                }
            }
        }
    }

    impl Drop for RunDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Publish a completed output atomically. Scratch files are private to this run.
    pub fn run(
        dir: &Path,
        model: impl FnOnce(&mut Files) -> Result<(), Error>,
    ) -> Result<(), Error> {
        run_with_ram(dir, usize::MAX, model)
    }

    /// Simulate the device's activation placement choice while running natively.
    pub fn run_with_ram(
        dir: &Path,
        external_ram: usize,
        model: impl FnOnce(&mut Files) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let temp = RunDirectory::new(dir)?;
        let mut files = Files {
            dir: dir.into(),
            temp: temp.0.clone(),
            files: BTreeMap::new(),
            external_ram,
            stats: [FileStats::default(); CACHE_FILE as usize + 1],
        };
        files.open(2)?;
        model(&mut files)?;
        files.open(2)?.flush().map_err(|_| Error::Io)?;
        drop(files);
        fs::rename(temp.0.join("output.bin"), dir.join("output.bin")).map_err(|_| Error::Io)
    }

    #[cfg(test)]
    #[test]
    fn cache_survives_success_and_failure() {
        let root = RunDirectory::new(&std::env::temp_dir()).unwrap();
        let path = root.0.join("cache.bin");
        assert!(run(&root.0, |io| io.len(CACHE_FILE).map(|_| ())).is_err());
        fs::write(&path, b"saved").unwrap();
        run(&root.0, |io| {
            let mut data = [0; 5];
            io.read(CACHE_FILE, 0, &mut data)?;
            assert_eq!(io.write(CACHE_FILE, 0, b"other"), Err(Error::Io));
            io.write(2, 0, &data)
        })
        .unwrap();
        assert_eq!(fs::read(path).unwrap(), b"saved");
        assert_eq!(fs::read(root.0.join("output.bin")).unwrap(), b"saved");
    }

    #[cfg(test)]
    #[test]
    fn overlapping_runs_keep_private_scratch_and_publish_only_on_success() {
        let root = RunDirectory::new(&std::env::temp_dir()).unwrap();
        run(&root.0, |outer| {
            outer.write(3, 0, b"outer")?;
            run(&root.0, |inner| {
                inner.write(3, 0, b"inner")?;
                inner.write(2, 0, b"ready")
            })?;
            let mut buf = [0; 5];
            outer.read(3, 0, &mut buf)?;
            assert_eq!(&buf, b"outer");
            outer.write(2, 0, b"partial")?;
            Err(Error::Shape)
        })
        .unwrap_err();
        assert_eq!(fs::read(root.0.join("output.bin")).unwrap(), b"ready");
        assert_eq!(fs::read_dir(&root.0).unwrap().count(), 1);
    }
}
