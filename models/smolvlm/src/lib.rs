//! SmolVLM-256M-Instruct: RGB -> SigLIP -> projected image slots -> greedy Llama.
#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;

mod cache;
mod compact;
mod vision;
use alloc::vec::Vec;
use core::{cell::Cell, ffi::CStr};
use nomi::{
    llm::{Config, Decoder, KvPrecision, Weights},
    stream::{ReadAt, StreamWeights},
};
use nomi_model_io::{Error, ModelIo};

type Result<T> = core::result::Result<T, Error>;
const VOCAB: usize = 49280;
const EOS: u32 = 49279;
const IMAGE: u32 = 49190;
const DIM: usize = 576;
const DECODER_WORDS: usize = 7 * 1024 * 1024 / 4;
const TEXT: Config = Config {
    dim: DIM,
    hidden: 1536,
    heads: 9,
    kv_heads: 3,
    layers: 30,
    vocab: VOCAB,
    max_context: 8192,
};

fn zeros<T: Default + Clone>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Memory)?;
    v.resize(n, T::default());
    Ok(v)
}

fn valid_side(side: usize) -> bool {
    (64..=512).contains(&side) && side.is_multiple_of(64)
}

struct Input {
    cache_key: Option<u32>,
    side: usize,
    ids: Vec<u32>,
    rgb: Vec<u8>,
    limit: usize,
    image_start: usize,
}

impl Input {
    fn open(io: &mut impl ModelIo, tag: &[u8; 8]) -> Result<Self> {
        let cached = match tag {
            b"SMINPUT1" => false,
            b"SMQUERY1" => true,
            _ => return Err(Error::Format),
        };
        let mut header = [0; 12];
        io.read(1, 8, &mut header)?;
        let word = |at| u32::from_le_bytes(header[at..at + 4].try_into().unwrap()) as usize;
        let (side, n, limit) = (word(0), word(4), word(8));
        if !valid_side(side) || !(1..=32).contains(&limit) || n == 0 || n > 112 - limit {
            return Err(Error::Shape);
        }
        let (cache_key, ids_at, pixels) = if cached {
            let mut key = [0; 4];
            io.read(1, 20, &mut key)?;
            (Some(u32::from_le_bytes(key)), 24, 0)
        } else {
            (None, 20, 3 * side * side)
        };
        let off = ids_at + 4 * n;
        if io.len(1)? != (off + pixels) as u64 {
            return Err(Error::Format);
        }
        let mut raw = zeros(n * 4)?;
        io.read(1, ids_at as u64, &mut raw)?;
        let mut ids = zeros(n)?;
        for (id, &bytes) in ids.iter_mut().zip(raw.as_chunks::<4>().0) {
            *id = u32::from_le_bytes(bytes);
        }
        if ids.iter().any(|&id| id as usize >= VOCAB) {
            return Err(Error::Format);
        }
        let count = (side / 64) * (side / 64);
        let image_start = ids
            .iter()
            .position(|&id| id == IMAGE)
            .ok_or(Error::Format)?;
        if ids.iter().filter(|&&id| id == IMAGE).count() != count
            || !ids[image_start..].starts_with(&[IMAGE; 64][..count])
        {
            return Err(Error::Format);
        }
        let mut rgb = zeros(pixels)?;
        if pixels > 0 {
            io.read(1, off as u64, &mut rgb)?;
        }
        Ok(Self {
            cache_key,
            side,
            ids,
            rgb,
            limit,
            image_start,
        })
    }
}

struct Section<'a, I> {
    io: &'a mut I,
    pending_phase: &'a Cell<Option<&'static CStr>>,
    parallel: bool,
    start: u64,
    end: u64,
}
impl<I: ModelIo> ReadAt for Section<'_, I> {
    fn projection_executor(&self) -> Option<&dyn nomi::conv::PlaneExecutor> {
        self.parallel.then(|| self.io.planes())
    }

    fn read_at(&mut self, off: u64, dst: &mut [u8]) -> core::result::Result<(), nomi::Error> {
        if let Some(phase) = self.pending_phase.take() {
            self.io.phase(phase);
        }
        let at = self.start.checked_add(off).ok_or(nomi::Error::ReadFailed)?;
        if at > self.end || dst.len() as u64 > self.end - at {
            return Err(nomi::Error::ReadFailed);
        }
        self.io
            .read(0, at, dst)
            .map_err(|_| nomi::Error::ReadFailed)
    }
}

#[derive(Default, Clone, Copy)]
struct Prediction {
    id: u32,
    score: f32,
    second: f32,
}

fn decoder_sizes(
    prompt: usize,
    limit: usize,
    images: usize,
    parallel: bool,
) -> Result<(usize, usize, usize)> {
    let work = TEXT
        .workspace(prompt + limit, KvPrecision::F32, 1024)
        .map_err(|_| Error::Shape)?;
    let scratch = TEXT.batch_elements(prompt).map_err(|_| Error::Shape)?;
    // Fit every prompt row before spending spare space on a larger BF16
    // read buffer. Even one overflow token would read all 30 layers again.
    let used = work + scratch + images + prompt + limit * size_of::<Prediction>() / 4;
    let reads = if parallel && used + 65536 <= DECODER_WORDS {
        65536
    } else {
        16384
    };
    if used + reads > DECODER_WORDS {
        return Err(Error::Memory);
    }
    Ok((work, scratch, reads))
}

#[test]
fn complete_prompts_fit_the_decoder_budget() {
    for parallel in [true, false] {
        for limit in 1..=32 {
            for n in 1..=112 - limit {
                let (work, scratch, reads) = decoder_sizes(n, limit, 64 * DIM, parallel).unwrap();
                assert_eq!(scratch, TEXT.batch_elements(n).unwrap());
                assert!(work + scratch + reads + 64 * DIM + n + limit * 3 <= DECODER_WORDS);
            }
        }
    }
    assert_eq!(decoder_sizes(84, 28, 64 * DIM, true).unwrap().2, 65536);
    assert_eq!(decoder_sizes(111, 1, 64 * DIM, true).unwrap().2, 16384);
}

fn generate(
    io: &mut impl ModelIo,
    start: u64,
    end: u64,
    input: &Input,
    images: &[f32],
) -> Result<Vec<Prediction>> {
    io.phase(c"language.prefill");
    // The decoder owns the reader. Deliver the decode mark at the first I/O
    // of the next generated token without exposing its model or KV state.
    let pending_phase = Cell::new(None);
    let parallel = io.planes().parallelism(2, DIM * 128) > 1;
    let batch = input.ids.len();
    let (work, scratch_words, read_words) =
        decoder_sizes(batch, input.limit, images.len(), parallel)?;
    let section = Section {
        io,
        start,
        end,
        pending_phase: &pending_phase,
        parallel,
    };
    let length = end - start;
    let mut buffer: Vec<f32> = zeros(read_words)?;
    let model = StreamWeights::open(section, length, bytemuck::cast_slice_mut(&mut buffer))
        .map_err(|_| Error::Format)?;
    if model.config() != TEXT {
        return Err(Error::Format);
    }
    let mut arena = zeros(work)?;
    let mut decoder = Decoder::with_logit_rows(
        model,
        batch + input.limit,
        &mut arena,
        KvPrecision::F32,
        1024,
    )
    .map_err(|_| Error::Shape)?;
    let mut scratch = zeros(scratch_words)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(input.limit)
        .map_err(|_| Error::Memory)?;
    for _ in 0..input.limit {
        let last = [result.last().map_or(0, |p: &Prediction| p.id)];
        let tokens = if result.is_empty() {
            input.ids.as_slice()
        } else {
            &last
        };
        let mut best = Prediction {
            id: 0,
            score: f32::NEG_INFINITY,
            second: f32::NEG_INFINITY,
        };
        decoder
            .visit_logits_with_embeddings(
                tokens,
                batch,
                &mut scratch,
                |pos| {
                    let row = pos.checked_sub(input.image_start)?;
                    images.get(row * DIM..row * DIM + DIM)
                },
                |first, rows| {
                    for (i, &v) in rows.iter().enumerate() {
                        if !v.is_finite() {
                            return Err(nomi::Error::InvalidModel);
                        }
                        if v > best.score {
                            best.second = best.score;
                            best.score = v;
                            best.id = (first + i) as u32;
                        } else if v > best.second {
                            best.second = v;
                        }
                    }
                    Ok(())
                },
            )
            .map_err(|e| match e {
                nomi::Error::ReadFailed => Error::Io,
                _ => Error::Format,
            })?;
        result.push(best);
        if result.len() == 1 {
            pending_phase.set(Some(c"language.decode"));
        }
        if best.id == EOS {
            break;
        }
    }
    Ok(result)
}

fn output(io: &mut impl ModelIo, tokens: &[Prediction], table: u64, end: u64) -> Result<()> {
    let text_start = table
        .checked_add(4 * (VOCAB as u64 + 1))
        .filter(|&v| v <= end)
        .ok_or(Error::Format)?;
    let mut text = Vec::new();
    for p in tokens {
        let mut bounds = [0; 8];
        io.read(0, table + 4 * u64::from(p.id), &mut bounds)?;
        let start = u32::from_le_bytes(bounds[..4].try_into().unwrap()) as u64;
        let stop = u32::from_le_bytes(bounds[4..].try_into().unwrap()) as u64;
        if stop < start || stop > end - text_start || stop - start > 1024 {
            return Err(Error::Format);
        }
        let n = (stop - start) as usize;
        if n > 0 {
            let before = text.len();
            text.try_reserve_exact(n).map_err(|_| Error::Memory)?;
            text.resize(before + n, 0);
            io.read(0, text_start + start, &mut text[before..])?;
        }
    }
    let decoded = alloc::string::String::from_utf8_lossy(&text);
    let text = decoded.as_bytes();
    let mut data = zeros(16 + tokens.len() * 12 + text.len())?;
    data[..8].copy_from_slice(b"SMGENER1");
    data[8..12].copy_from_slice(&(tokens.len() as u32).to_le_bytes());
    data[12..16].copy_from_slice(&(text.len() as u32).to_le_bytes());
    for (record, p) in data[16..].chunks_exact_mut(12).zip(tokens) {
        record[..4].copy_from_slice(&p.id.to_le_bytes());
        record[4..8].copy_from_slice(&p.score.to_le_bytes());
        record[8..].copy_from_slice(&p.second.to_le_bytes());
    }
    data[16 + 12 * tokens.len()..].copy_from_slice(text);
    io.write(2, 0, &data)
}

pub fn run(io: &mut impl ModelIo) -> Result<()> {
    io.phase(c"input");
    let mut header = [0; 24];
    io.read(0, 0, &mut header)?;
    let io = &mut compact::ModelFile::open(io, &mut header)?;
    let layout = match &header[..8] {
        b"NSMOL001" => vision::DownLayout::Rows,
        b"NSMOL002" => vision::DownLayout::Bands,
        _ => return Err(Error::Format),
    };
    let text = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let table = u64::from_le_bytes(header[16..].try_into().unwrap());
    let end = io.len(0)?;
    if text < 24 || table < text || table > end {
        return Err(Error::Format);
    }

    let mut input_tag = [0; 8];
    io.read(1, 0, &mut input_tag)?;
    if &input_tag == b"SMIMAGE1" {
        return cache::encode(io, text, layout);
    }
    let mut input = Input::open(io, &input_tag)?;
    let images = if let Some(key) = input.cache_key {
        cache::load(io, input.side, key)?
    } else {
        vision::run(
            io,
            core::mem::take(&mut input.rgb),
            input.side,
            text,
            layout,
        )?
    };
    let generated = generate(io, text, table, &input, &images)?;
    io.phase(c"tokenizer.output");
    output(io, &generated, table, end)
}
