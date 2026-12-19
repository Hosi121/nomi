//! Extract real activation tiles or measure sparsity in a verified 8 MiB host run.
//! Only the new fixture directory is writable. Source files stay read-only.
#[path = "record_depth/sparsity.rs"]
mod sparsity;

use nomi_depth::replay;
use nomi_model_io::{Error, ModelIo, host};
use std::{
    cell::RefCell,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

#[derive(Default)]
struct Tensors {
    model: Vec<u8>,
    input: Vec<u8>,
}

struct Source {
    files: [File; 3],
    verified: u64,
    tensors: RefCell<Tensors>,
    scan: Option<RefCell<sparsity::Scan>>,
}

impl ModelIo for Source {
    fn external_ram_bytes(&self) -> usize {
        8 << 20
    }

    fn len(&mut self, file: u32) -> Result<u64, Error> {
        Ok(self
            .files
            .get(file as usize)
            .ok_or(Error::Format)?
            .metadata()
            .map_err(|_| Error::Io)?
            .len())
    }

    fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        let f = self.files.get_mut(file as usize).ok_or(Error::Format)?;
        f.seek(SeekFrom::Start(offset)).map_err(|_| Error::Io)?;
        f.read_exact(out).map_err(|_| Error::Io)
    }

    fn write(&mut self, file: u32, offset: u64, data: &[u8]) -> Result<(), Error> {
        if file != 2 || offset != self.verified {
            return Err(Error::Format);
        }
        let mut reference = vec![0; data.len()];
        self.read(2, offset, &mut reference)?;
        if reference != data {
            return Err(Error::Format);
        }
        self.verified += data.len() as u64;
        Ok(())
    }

    fn observe_f32(&self, name: &'static str, values: &[f32]) -> Result<(), Error> {
        if let Some(scan) = &self.scan {
            return scan.borrow_mut().observe(name, values);
        }
        let mut tensors = self.tensors.borrow_mut();
        let file = match name {
            "gelu" | "predict" => &mut tensors.input,
            "weights" | "bias" => &mut tensors.model,
            "query" | "key" | "value" | "attended" | "activated" => return Ok(()),
            _ => return Err(Error::Format),
        };
        file.extend_from_slice(bytemuck::cast_slice(values));
        Ok(())
    }
}

fn main() -> std::io::Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [source, destination] = args.as_slice() else {
        eprintln!("usage: record_depth DEPTH_DIRECTORY NEW_REPLAY_DIRECTORY|--sparsity");
        std::process::exit(2)
    };
    let profile = destination.as_os_str() == "--sparsity";
    if !profile && destination.try_exists()? {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "choose a new replay directory",
        ));
    }
    let mut io = Source {
        files: [
            File::open(source.join("model.bin"))?,
            File::open(source.join("input.bin"))?,
            File::open(source.join("output.bin"))?,
        ],
        verified: 0,
        scan: profile.then(RefCell::default),
        tensors: RefCell::new(Tensors {
            model: replay::MAGIC.to_vec(),
            input: Vec::new(),
        }),
    };
    let mut header = [0; 24];
    io.files[1].read_exact(&mut header)?;
    if cfg!(target_endian = "big")
        || &header[..8] != b"NDRGB001"
        || header[16..] != [518u32.to_le_bytes(); 2].concat()
    {
        return Err(std::io::Error::other(
            "expected a 518x518 NDRGB001 network input on a little-endian host",
        ));
    }
    nomi_depth::run(&mut io).map_err(|e| {
        std::io::Error::other(format!(
            "Depth capture or reference comparison failed: {e:?}"
        ))
    })?;
    if io.verified != io.files[2].metadata()?.len() {
        return Err(std::io::Error::other("incomplete Depth reference"));
    }
    if let Some(scan) = io.scan {
        return scan.into_inner().report();
    }
    let tensors = io.tensors.into_inner();
    fs::create_dir(destination)?;
    fs::write(destination.join("model.bin"), tensors.model)?;
    fs::write(destination.join("input.bin"), tensors.input)?;
    host::run(destination, replay::run)
        .map_err(|e| std::io::Error::other(format!("Depth replay failed: {e:?}")))?;
    println!(
        "Verified {} depth bytes and wrote {}",
        io.verified,
        destination.display()
    );
    Ok(())
}
