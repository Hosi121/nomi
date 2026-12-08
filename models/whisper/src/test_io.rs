//! In-memory SD files for tests using the real checkpoint and its fixture.
extern crate std;
use alloc::{vec, vec::Vec};
use nomi_model_io::{Error, ModelIo};
use std::{env, fs, path::PathBuf};

pub(super) struct Memory {
    pub files: [Vec<u8>; 6],
}

impl Memory {
    pub fn trained(with_audio: bool) -> Self {
        let path = PathBuf::from(env::var_os("NOMI_WHISPER_MODEL").expect("NOMI_WHISPER_MODEL"));
        let mut files = core::array::from_fn(|_| vec![]);
        files[0] = fs::read(&path).unwrap();
        if with_audio {
            files[1] = fs::read(path.with_file_name("input.bin")).unwrap();
        }
        Self { files }
    }
}

impl ModelIo for Memory {
    fn len(&mut self, id: u32) -> Result<u64, Error> {
        Ok(self.files.get(id as usize).ok_or(Error::Io)?.len() as u64)
    }
    fn read(&mut self, id: u32, at: u64, out: &mut [u8]) -> Result<(), Error> {
        let src = self.files.get(id as usize).ok_or(Error::Io)?;
        out.copy_from_slice(&src[at as usize..][..out.len()]);
        Ok(())
    }
    fn write(&mut self, id: u32, at: u64, data: &[u8]) -> Result<(), Error> {
        let dst = self.files.get_mut(id as usize).ok_or(Error::Io)?;
        let end = at as usize + data.len();
        if end > dst.len() {
            dst.resize(end, 0);
        }
        dst[at as usize..end].copy_from_slice(data);
        Ok(())
    }
}
