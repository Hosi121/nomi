//! Random access to model, input, output and optional scratch files on an SD card.
#![cfg_attr(not(feature = "std"), no_std)]

pub mod binary16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Io,
    Format,
    Shape,
    Memory,
}

pub trait ModelIo {
    /// Attribute subsequent model work to this stage until the next mark.
    fn phase(&mut self, _name: &'static core::ffi::CStr) {}

    /// External RAM capacity used for choosing between resident and SD-backed activations.
    /// Allocation remains fallible on each plan.
    fn external_ram_bytes(&self) -> usize {
        usize::MAX
    }

    /// Compute workers only access borrowed memory. File I/O stays on the caller.
    fn planes(&self) -> &dyn nomi::conv::PlaneExecutor {
        &nomi::conv::SerialPlanes
    }

    fn len(&mut self, file: u32) -> Result<u64, Error>;
    fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<(), Error>;
    fn write(&mut self, file: u32, offset: u64, data: &[u8]) -> Result<(), Error>;
}

#[cfg(feature = "std")]
pub mod host {
    use super::{Error, ModelIo};
    use std::{
        collections::BTreeMap,
        fs::{self, File, OpenOptions},
        io::{ErrorKind, Read, Seek, SeekFrom, Write},
        path::{Path, PathBuf},
        sync::atomic::{AtomicUsize, Ordering},
    };

    pub struct Files {
        dir: PathBuf,
        temp: PathBuf,
        files: BTreeMap<u32, File>,
        external_ram: usize,
    }

    impl Files {
        fn open(&mut self, id: u32) -> Result<&mut File, Error> {
            if let std::collections::btree_map::Entry::Vacant(entry) = self.files.entry(id) {
                let name = match id {
                    0 => "model.bin".into(),
                    1 => "input.bin".into(),
                    2 => "output.bin".into(),
                    n => format!("tmp{n}.bin"),
                };
                let writable = id >= 2;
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
                .map_err(|_| Error::Io)
        }

        fn write(&mut self, id: u32, offset: u64, data: &[u8]) -> Result<(), Error> {
            if id < 2 {
                return Err(Error::Io);
            }
            let file = self.open(id)?;
            file.seek(SeekFrom::Start(offset))
                .and_then(|_| file.write_all(data))
                .map_err(|_| Error::Io)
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
        };
        files.open(2)?;
        model(&mut files)?;
        files.open(2)?.flush().map_err(|_| Error::Io)?;
        drop(files);
        fs::rename(temp.0.join("output.bin"), dir.join("output.bin")).map_err(|_| Error::Io)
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
