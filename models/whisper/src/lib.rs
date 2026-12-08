//! Whisper tiny.en, English greedy transcription of a single 16 kHz PCM clip.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod archive;
mod audio;
mod layers;
mod transformer;

use alloc::{vec, vec::Vec};
use archive::{Archive, Tensor};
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
const MAX_STEPS: usize = MAX_TOKENS + 2;
const TILE: usize = 16;
const VOCAB: usize = 51864;
const EOT: usize = 50256;
const SOT: usize = 50257;
const NO_TIMESTAMPS: usize = 50362;

fn suppress(archive: &Archive, io: &mut impl ModelIo) -> Result<Vec<bool>, Error> {
    let (offset, bytes) = archive.region("suppressed")?;
    if bytes > VOCAB * 4 || bytes % 4 != 0 {
        return Err(Error::Format);
    }
    let mut ids = vec![0u32; bytes / 4];
    io.read(0, offset, bytemuck::cast_slice_mut(&mut ids))?;
    let mut mask = vec![false; VOCAB];
    for id in ids {
        *mask.get_mut(id as usize).ok_or(Error::Format)? = true;
    }
    Ok(mask)
}

fn select(
    io: &mut impl ModelIo,
    embedding: Tensor,
    x: &[f32],
    mask: &[bool],
    first: bool,
) -> Result<usize, Error> {
    const BATCH: usize = 128;
    let mut weights = vec![0.; BATCH * D];
    let mut maximum = f32::NEG_INFINITY;
    let mut best = None;
    for row in (0..VOCAB).step_by(BATCH) {
        let n = BATCH.min(VOCAB - row);
        let tile = &mut weights[..n * D];
        embedding.read(io, row * D, tile)?;
        for (i, w) in tile.chunks_exact(D).enumerate() {
            let token = row + i;
            if mask[token] || (first && (token == EOT || token == 220)) {
                continue;
            }
            let score = w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
            if score > maximum {
                maximum = score;
                best = Some(token);
            }
        }
    }
    best.ok_or(Error::Format)
}

fn output(archive: &Archive, io: &mut impl ModelIo, ids: &[u32]) -> Result<(), Error> {
    let timestamp_begin = NO_TIMESTAMPS + 1;
    let offsets = archive.array("bpe.starts", timestamp_begin + 1)?;
    let (spelling, bytes) = archive.region("bpe.bytes")?;
    let mut text = Vec::new();
    for &id in ids {
        // No-timestamps mode normally selects text IDs followed by EOT.
        if id as usize == EOT {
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
    let input = audio::frontend(&archive, io)?;
    transformer::encode(&archive, io, input)?;
    let mask = suppress(&archive, io)?;
    let embedding = archive.tensor("decoder.token_embedding.weight", VOCAB * D)?;
    let positional = archive.tensor("decoder.positional_embedding", TEXT_CTX * D)?;
    let mut ids = Vec::new();
    let mut token = SOT;
    for pos in 0..MAX_STEPS - 1 {
        let mut x = vec![0.; D];
        let mut p = vec![0.; D];
        embedding.read(io, token * D, &mut x)?;
        positional.read(io, pos * D, &mut p)?;
        layers::add(&mut x, &p);
        let x = transformer::decoder_step(&archive, io, x, pos)?;
        if pos == 0 {
            token = NO_TIMESTAMPS;
            continue;
        }
        token = select(io, embedding, &x, &mask, pos == 1)?;
        ids.push(token as u32);
        if token == EOT {
            break;
        }
    }
    // If 224 predictions exhausted the budget, return the actual predictions.
    // Callers distinguish this case from a predicted EOT via the final ID.
    output(&archive, io, &ids)
}
