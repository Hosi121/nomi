//! Isolate the audio projections and autoregressive decoder. A capture holds
//! all 1,500 positions after encoder.ln_post in channel-major FP32 order.
use crate::{D, Input, POSITIONS, archive::read_floats, transcribe};
use nomi_model_io::{Error, FeatureValues, ModelIo};

const MAGIC: &[u8; 8] = b"NWHAUD01";
const ELEMENTS: usize = D * POSITIONS;

/// Prepare a replay on the host with the ordinary 30-second PCM frontend.
#[cfg(not(target_os = "none"))]
pub fn capture(io: &mut impl ModelIo) -> Result<(), Error> {
    if cfg!(target_endian = "big") {
        return Err(Error::Format);
    }
    let archive = crate::Archive::open(io)?;
    let planes = crate::encode(&archive, io)?;
    io.phase(c"output");
    io.write(2, 0, MAGIC)?;
    crate::archive::write_floats(io, 2, MAGIC.len() as u64, &planes)
}

pub(super) fn load(io: &mut impl ModelIo) -> Result<FeatureValues, Error> {
    io.phase(c"load_audio");
    if io.len(1)? != (MAGIC.len() + ELEMENTS * 4) as u64 {
        return Err(Error::Format);
    }
    let mut header = [0; 8];
    io.read(1, 0, &mut header)?;
    if &header != MAGIC {
        return Err(Error::Format);
    }
    let mut planes = FeatureValues::zeros(ELEMENTS)?;
    read_floats(io, 1, MAGIC.len() as u64, &mut planes)?;
    io.phase(c"cross_projections");
    Ok(planes)
}

/// Use the same projection, history, ranking and output paths as PCM inference.
pub fn run(io: &mut impl ModelIo) -> Result<(), Error> {
    transcribe(io, Input::Encoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_io::Memory;
    use alloc::vec::Vec;

    #[test]
    fn require_all_normalized_planes_and_preserve_their_bits() {
        let mut io = Memory {
            files: core::array::from_fn(|_| Vec::new()),
        };
        let n = MAGIC.len() + ELEMENTS * 4;
        io.files[1].resize(n, 0);
        assert!(matches!(load(&mut io), Err(Error::Format)));
        io.files[1][..8].copy_from_slice(MAGIC);
        io.files[1][8..12].copy_from_slice(&(-0.0f32).to_le_bytes());
        io.files[1][n - 4..].copy_from_slice(&0x7fc0_1234u32.to_le_bytes());
        let values = load(&mut io).unwrap();
        assert_eq!(values[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(values[ELEMENTS - 1].to_bits(), 0x7fc0_1234);
        for size in [n + 1, n - 1, 960_000, 0] {
            io.files[1].resize(size, 0);
            assert!(matches!(load(&mut io), Err(Error::Format)));
        }
    }

    #[test]
    #[ignore = "requires NOMI_WHISPER_MODEL and its companion input.bin"]
    fn complete_output_matches_pcm_inference() {
        let mut io = Memory::trained(true);
        crate::run(&mut io).unwrap();
        let expected = core::mem::take(&mut io.files[2]);
        capture(&mut io).unwrap();
        io.files[1] = core::mem::take(&mut io.files[2]);
        for file in &mut io.files[3..] {
            file.clear();
        }
        run(&mut io).unwrap();
        assert_eq!(io.files[2], expected);
    }
}
