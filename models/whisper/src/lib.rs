//! Whisper tiny and tiny.en greedy decoding of a single 16 kHz PCM clip.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod archive;
mod audio;
mod classifier;
mod layers;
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
const TILE: usize = 16;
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

pub fn run(io: &mut impl ModelIo) -> Result<(), Error> {
    if cfg!(target_endian = "big") {
        return Err(Error::Format);
    }
    let archive = Archive::open(io)?;
    let decoding = Decoding::read(&archive, io)?;
    let embedding = Embedding::open(&archive, decoding.vocab)?;
    #[cfg(feature = "classifier-bench")]
    if io.len(1)? >= 8 {
        let mut magic = [0; 8];
        io.read(1, 0, &mut magic)?;
        if &magic == b"NWHQRY01" {
            io.phase(c"vocabulary");
            let mask = suppress(&archive, io, &decoding)?;
            return classifier::benchmark(io, &embedding, &mask);
        }
    }
    io.phase(c"frontend");
    let input = audio::frontend(&archive, io)?;
    io.phase(c"encoder");
    transformer::encode(&archive, io, input)?;
    io.phase(c"decoder");
    let mask = suppress(&archive, io, &decoding)?;
    let positional = archive.tensor("decoder.positional_embedding", TEXT_CTX * D)?;
    let mut ids = Vec::new();
    let mut token = decoding.prefix[0];
    for pos in 0..decoding.prefix.len() + MAX_TOKENS - 1 {
        io.phase(c"decoder");
        let mut x = vec![0.; D];
        let mut p = vec![0.; D];
        embedding.row(io, token, &mut x)?;
        positional.read(io, pos * D, &mut p)?;
        layers::add(&mut x, &p);
        let x = transformer::decoder_step(&archive, io, x, pos)?;
        if let Some(&next) = decoding.prefix.get(pos + 1) {
            token = next;
            continue;
        }
        io.phase(c"vocabulary");
        token = embedding.select(io, &x, &mask, pos + 1 == decoding.prefix.len())?;
        ids.push(token as u32);
        if token == decoding.eot {
            break;
        }
    }
    // If 224 predictions exhausted the budget, return the actual predictions.
    // Callers distinguish this case from a predicted EOT via the final ID.
    io.phase(c"output");
    output(&archive, io, &ids, &decoding)
}
