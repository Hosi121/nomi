#![cfg_attr(target_os = "none", no_std)]

use nomi_model_io::{Error, ModelIo};

pub fn run(name: &str, io: &mut impl ModelIo) -> Result<(), Error> {
    io.phase(c"input");
    match (name, io) {
        #[cfg(feature = "sam")]
        ("sam", io) => nomi_sam::run(io),
        #[cfg(feature = "depth")]
        ("depth", io) => nomi_depth::run(io),
        #[cfg(feature = "depth-replay")]
        ("depth-replay", io) => nomi_depth::replay::run(io),
        #[cfg(feature = "attention")]
        ("attention", io) => nomi_depth::probe::run(io),
        #[cfg(feature = "whisper")]
        ("whisper", io) => nomi_whisper::run(io),
        #[cfg(all(feature = "whisper-replay", not(target_os = "none")))]
        ("whisper-encode", io) => nomi_whisper::replay::capture(io),
        #[cfg(feature = "whisper-replay")]
        ("whisper-replay", io) => nomi_whisper::replay::run(io),
        #[cfg(feature = "vilt")]
        ("vilt", io) => nomi_vilt::run(io),
        #[cfg(feature = "promptsam")]
        ("promptsam", io) => nomi_promptsam::run(io),
        #[cfg(feature = "smolvlm")]
        ("smolvlm", io) => nomi_smolvlm::run(io),
        _ => Err(Error::Format),
    }
}

#[cfg(target_os = "none")]
mod esp;
