//! EfficientSAM-Ti and EfficientSAM-S on streamed FP32 weights. One image embedding is reused by
//! every prompt in a request; each receives all three learned masks and scores.
#![no_std]
extern crate alloc;
use alloc::vec::Vec;
use nomi_model_io::{Error, ModelIo};
mod decoder;
mod encoder;
mod layers;
mod masks;
mod session;
mod staged;
mod weights;
pub use session::{EncodedImage, Point, Predictor};
type Result<T> = core::result::Result<T, Error>;

fn filled<T: Clone>(size: usize, value: T) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(size).map_err(|_| Error::Memory)?;
    values.resize(size, value);
    Ok(values)
}

// The decoder maps the same small lists of feature tensors through many
// operations. Keep allocation and error cleanup in one implementation.
#[inline(never)]
fn try_map<T, U>(items: &[T], map: &mut dyn FnMut(&T) -> Result<U>) -> Result<Vec<U>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(items.len())
        .map_err(|_| Error::Memory)?;
    for item in items {
        values.push(map(item)?);
    }
    Ok(values)
}

fn word(raw: &[u8], i: usize) -> usize {
    u32::from_le_bytes(raw[i..i + 4].try_into().unwrap()) as usize
}

/// Run an RGB inference, create a prompt-free image cache, or decode a saved
/// cache. The request magic in file one selects the operation.
pub fn run(io: &mut impl ModelIo) -> Result<()> {
    let mut header = [0u8; 24];
    io.read(1, 0, &mut header[..12])?;
    let input_size = io.len(1)?;
    let mut interactive = None;
    let (image, mut position, queries) = match &header[..8] {
        b"ESAMDEC1" | b"ESAMSEQ1" => {
            let count = word(&header, 8);
            let offset = if &header[..8] == b"ESAMSEQ1" {
                io.read(1, 12, &mut header[12..16])?;
                interactive = Some(word(&header, 12));
                16
            } else {
                12
            };
            let image = EncodedImage::load(io, 1, offset)?;
            let position = offset + image.serialized_size() as u64;
            (image, position, count)
        }
        b"ESAMRGB1" | b"ESAMENC1" => {
            io.read(1, 12, &mut header[12..])?;
            let dims =
                session::Dimensions::new(word(&header, 8), word(&header, 12), word(&header, 16))?;
            let count = word(&header, 20);
            let position = 24 + (dims.pixels() * 3) as u64;
            let only_encode = &header[..8] == b"ESAMENC1";
            if only_encode && (position != input_size || count != 0)
                || !only_encode && (count == 0 || position + 16 * count as u64 > input_size)
            {
                return Err(Error::Format);
            }
            let mut rgb = filled(3 * dims.pixels(), 0u8)?;
            io.read(1, 24, &mut rgb)?;
            let image = EncodedImage::encode(io, &rgb, dims.width, dims.height, dims.side)?;
            if only_encode {
                return image.save(io, 2, 0);
            }
            (image, position, count)
        }
        _ => return Err(Error::Format),
    };
    if queries == 0 || position + 16 * queries as u64 > input_size {
        return Err(Error::Format);
    }
    let stride = image.dims.bytes_per_query() as u64;
    let mut predictor = Predictor::new(io, image)?;
    let capacity = if let Some(budget) = interactive {
        predictor.reserve_reuse(budget)?;
        1
    } else {
        predictor.batch_capacity().min(queries)
    };
    let mut pending = Vec::new();
    pending
        .try_reserve_exact(capacity)
        .map_err(|_| Error::Memory)?;
    let mut offset = 0u64;
    for i in 0..queries {
        if interactive.is_some() {
            // Include prompt reads and mask writes. Finish each response
            // before reading any bytes of the next prompt.
            predictor.begin_query(i == 0);
        }
        let mut count = [0u8; 4];
        predictor.io().read(1, position, &mut count)?;
        let count = word(&count, 0);
        if !(1..=6).contains(&count) {
            return Err(Error::Format);
        }
        let mut raw = [0u8; 72];
        predictor
            .io()
            .read(1, position + 4, &mut raw[..count * 12])?;
        position += (4 + count * 12) as u64;
        let mut points = [decoder::PAD; 6];
        for (p, fields) in points.iter_mut().zip(raw[..count * 12].chunks_exact(12)) {
            *p = Point {
                x: f32::from_bits(word(fields, 0) as u32),
                y: f32::from_bits(word(fields, 4) as u32),
                label: word(fields, 8) as i32,
            };
        }
        pending.push(predictor.pad(&points[..count])?);
        if pending.len() == capacity || i + 1 == queries {
            predictor.predict_padded(&pending, offset)?;
            offset = offset
                .checked_add(pending.len() as u64 * stride)
                .ok_or(Error::Shape)?;
            pending.clear();
        }
    }
    if position != input_size {
        return Err(Error::Format);
    }
    Ok(())
}
