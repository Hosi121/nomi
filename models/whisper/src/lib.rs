//! Whisper tiny and tiny.en greedy decoding of a single 16 kHz PCM clip.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod archive;
mod audio;
mod classifier;
mod decoder;
mod head;
mod layers;
#[cfg(feature = "replay")]
pub mod replay;
#[cfg(test)]
mod test_io;
mod transformer;

use alloc::{vec, vec::Vec};
use archive::Archive;
use classifier::{Embedding, Mask};
use nomi_model_io::{Error, ModelIo};

const D: usize = 384;
const HEADS: usize = 6;
const HEAD: usize = D / HEADS;
const LAYERS: usize = 4;
const FF: usize = 4 * D;
const POSITIONS: usize = 1500;
const FRAMES: usize = POSITIONS * 2;
const TEXT_CTX: usize = 448;
const MAX_TOKENS: usize = TEXT_CTX / 2;
const MAX_PREFIX: usize = 4;
const MAX_STEPS: usize = MAX_TOKENS + MAX_PREFIX;
// Fill complete eight-position groups for the integer bound. The P4
// projection also consumes six positions per strip. On S3, forty rows
// of 1,536 channels fit the aligned 256 KiB allocation class.
const TRANSFORMER_TILE: usize = if nomi::conv::pointwise_row_group(D, 60) == 4 {
    48
} else if cfg!(target_arch = "riscv32") {
    14
} else if cfg!(target_arch = "xtensa") {
    40
} else {
    16
};

struct Decoding {
    vocab: usize,
    eot: usize,
    timestamp: usize,
    blank: usize,
    prefix: Vec<usize>,
}

impl Decoding {
    fn read(archive: &Archive, io: &mut impl ModelIo) -> Result<Self, Error> {
        let Some((offset, bytes)) = archive.optional_region("decoding") else {
            // All historical archives held the English-only tokenizer.
            return Ok(Self {
                vocab: 51864,
                eot: 50256,
                timestamp: 50363,
                blank: 220,
                prefix: vec![50257, 50362],
            });
        };
        if bytes % 4 != 0 || !(6 * 4..=(4 + MAX_PREFIX) * 4).contains(&bytes) {
            return Err(Error::Format);
        }
        let mut data = vec![0u32; bytes / 4];
        io.read(0, offset, bytemuck::cast_slice_mut(&mut data))?;
        let vocab = data[0] as usize;
        if !(51864..=51865).contains(&vocab)
            || data[1..].iter().any(|&v| v as usize >= vocab)
            || data[1] >= data[2]
        {
            return Err(Error::Format);
        }
        Ok(Self {
            vocab,
            eot: data[1] as usize,
            timestamp: data[2] as usize,
            blank: data[3] as usize,
            prefix: data[4..].iter().map(|&v| v as usize).collect(),
        })
    }
}

fn suppress(archive: &Archive, io: &mut impl ModelIo, decoding: &Decoding) -> Result<Mask, Error> {
    let (offset, bytes) = archive.region("suppressed")?;
    if bytes > decoding.vocab * 4 || bytes % 4 != 0 {
        return Err(Error::Format);
    }
    let mut ids = vec![0u32; bytes / 4];
    io.read(0, offset, bytemuck::cast_slice_mut(&mut ids))?;
    let mut mask = vec![false; decoding.vocab];
    for id in ids {
        *mask.get_mut(id as usize).ok_or(Error::Format)? = true;
    }
    Ok(Mask {
        always: mask,
        first_only: [decoding.eot, decoding.blank],
    })
}

fn output(
    archive: &Archive,
    io: &mut impl ModelIo,
    ids: &[u32],
    decoding: &Decoding,
) -> Result<(), Error> {
    let timestamp_begin = decoding.timestamp;
    let offsets = archive.array("bpe.starts", timestamp_begin + 1)?;
    let (spelling, bytes) = archive.region("bpe.bytes")?;
    let mut text = Vec::new();
    for &id in ids {
        // No-timestamps mode normally selects text IDs followed by EOT.
        if id as usize == decoding.eot {
            break;
        }
        if id as usize >= timestamp_begin {
            continue;
        }
        let mut pair = [0u32; 2];
        io.read(
            0,
            offsets + u64::from(id) * 4,
            bytemuck::cast_slice_mut(&mut pair),
        )?;
        let (a, b) = (pair[0] as usize, pair[1] as usize);
        if b < a || b > bytes || b - a > 256 {
            return Err(Error::Format);
        }
        let old = text.len();
        text.resize(old + b - a, 0);
        io.read(0, spelling + a as u64, &mut text[old..])?;
    }
    let spelling = alloc::string::String::from_utf8_lossy(&text);
    let text = spelling.as_bytes();
    let mut result = Vec::with_capacity(16 + ids.len() * 4 + text.len());
    result.extend_from_slice(b"NWHOUT01");
    result.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    result.extend_from_slice(&(text.len() as u32).to_le_bytes());
    result.extend_from_slice(bytemuck::cast_slice(ids));
    result.extend_from_slice(text);
    io.write(2, 0, &result)
}

enum Input {
    Pcm,
    #[cfg(feature = "replay")]
    Encoded,
}

fn encode(archive: &Archive, io: &mut impl ModelIo) -> Result<nomi_model_io::FeatureValues, Error> {
    io.phase(c"frontend");
    let input = audio::frontend(archive, io)?;
    io.phase(c"encoder");
    transformer::encode(archive, io, input)
}

pub fn run(io: &mut impl ModelIo) -> Result<(), Error> {
    transcribe(io, Input::Pcm)
}

fn transcribe(io: &mut impl ModelIo, input: Input) -> Result<(), Error> {
    if cfg!(target_endian = "big") {
        return Err(Error::Format);
    }
    let archive = Archive::open(io)?;
    let decoding = Decoding::read(&archive, io)?;
    let embedding = Embedding::open(&archive, decoding.vocab)?;
    #[cfg(feature = "classifier-bench")]
    if matches!(input, Input::Pcm) && io.len(1)? >= 8 {
        let mut magic = [0; 8];
        io.read(1, 0, &mut magic)?;
        if &magic == b"NWHQRY01" {
            io.phase(c"vocabulary");
            let mask = suppress(&archive, io, &decoding)?;
            return classifier::benchmark(io, &embedding, &mask);
        }
    }
    // The two cross-attention files hold the first three layers. The final
    // layer stays live after the encoder releases its working set.
    // File 5 holds only the suffix of long decoder self-attention histories.
    // Leave the original 8 MiB plan available for live tensors.
    const CROSS: usize = (LAYERS - 1) * POSITIONS * D * 4;
    let mut scratch = nomi_model_io::Scratch::new(io, 8 << 20, [CROSS, CROSS]);
    let io = &mut scratch;
    let source = match input {
        Input::Pcm => encode(&archive, io)?,
        #[cfg(feature = "replay")]
        Input::Encoded => replay::load(io)?,
    };
    let last = transformer::project_audio(&archive, io, source)?;
    io.phase(c"decoder");
    let mask = suppress(&archive, io, &decoding)?;
    let positional = archive.tensor("decoder.positional_embedding", TEXT_CTX * D)?;
    let mut ids = Vec::new();
    let mut next = [0usize];
    let mut pos = 0;
    let mut state = decoder::State::new(&archive, io);
    for step in 0..MAX_TOKENS {
        io.phase(c"decoder");
        // The entire fixed prompt is known before the first prediction. Later
        // tokens are chosen from the preceding logits and run one at a time.
        let tokens = if step == 0 {
            &decoding.prefix[..]
        } else {
            &next
        };
        let mut x = vec![0.; tokens.len() * D];
        let mut p = vec![0.; D];
        for (i, (&token, row)) in tokens.iter().zip(x.chunks_exact_mut(D)).enumerate() {
            embedding.row(io, token, row)?;
            positional.read(io, (pos + i) * D, &mut p)?;
            layers::add(row, &p);
        }
        let x = transformer::decoder_step(&archive, io, x, pos, &last, &mut state)?;
        pos += tokens.len();
        io.phase(c"vocabulary");
        next[0] = embedding.select(io, &x[x.len() - D..], &mask, step == 0)?;
        ids.push(next[0] as u32);
        if next[0] == decoding.eot {
            break;
        }
    }
    // If 224 predictions exhausted the budget, return the actual predictions.
    // Callers distinguish this case from a predicted EOT via the final ID.
    io.phase(c"output");
    output(&archive, io, &ids, &decoding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires NOMI_WHISPER_MODEL and its companion input.bin"]
    fn batched_prompt_matches_every_sequential_state_and_cached_key_value() {
        let mut io = test_io::Memory::trained(true);
        let archive = Archive::open(&mut io).unwrap();
        let decoding = Decoding::read(&archive, &mut io).unwrap();
        let audio = audio::frontend(&archive, &mut io).unwrap();
        let source = transformer::encode(&archive, &mut io, audio).unwrap();
        let last = transformer::project_audio(&archive, &mut io, source).unwrap();

        let embedding = Embedding::open(&archive, decoding.vocab).unwrap();
        let positional = archive
            .tensor("decoder.positional_embedding", TEXT_CTX * D)
            .unwrap();
        let mut prompt = vec![0.; D * decoding.prefix.len()];
        let mut p = vec![0.; D];
        for (pos, (&id, row)) in decoding
            .prefix
            .iter()
            .zip(prompt.chunks_exact_mut(D))
            .enumerate()
        {
            embedding.row(&mut io, id, row).unwrap();
            positional.read(&mut io, pos * D, &mut p).unwrap();
            layers::add(row, &p);
        }
        let initial = io.files[5].clone();
        let mut expected = Vec::new();
        let mut state = decoder::State::new(&archive, &io);
        for (pos, row) in prompt.chunks_exact(D).enumerate() {
            expected.extend(
                transformer::decoder_step(&archive, &mut io, row.to_vec(), pos, &last, &mut state)
                    .unwrap(),
            );
        }
        let sequential_cache = core::mem::replace(&mut io.files[5], initial);
        let sequential_history = state.history.clone();
        state.history.fill(0.);
        let actual =
            transformer::decoder_step(&archive, &mut io, prompt, 0, &last, &mut state).unwrap();
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(&a, &b)| a.to_bits() == b.to_bits())
        );
        assert!(io.files[5] == sequential_cache);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&state.history),
            bytemuck::cast_slice::<_, u8>(&sequential_history)
        );
    }
}
