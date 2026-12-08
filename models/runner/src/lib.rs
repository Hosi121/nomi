#![cfg_attr(target_os = "none", no_std)]

use nomi_model_io::{Error, ModelIo};

pub fn run(name: &str, io: &mut impl ModelIo) -> Result<(), Error> {
    match (name, io) {
        #[cfg(feature = "sam")]
        ("sam", io) => nomi_sam::run(io),
        #[cfg(feature = "depth")]
        ("depth", io) => nomi_depth::run(io),
        #[cfg(feature = "whisper")]
        ("whisper", io) => nomi_whisper::run(io),
        #[cfg(feature = "vilt")]
        ("vilt", io) => nomi_vilt::run(io),
        _ => Err(Error::Format),
    }
}

#[cfg(target_os = "none")]
mod esp;
