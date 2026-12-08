//! Persistent connector outputs. Every scalar retains its FP32 bit pattern.
use super::{DIM, Error, ModelIo, Result, valid_side, vision, zeros};
use alloc::vec::Vec;
use nomi_model_io::CACHE_FILE;

const HEADER: usize = 36;
const MODEL_TAG: [u8; 8] = [0x74, 0xde, 0xa5, 0x90, 0x40, 0x32, 0xe5, 0xae];

fn fingerprint(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811c9dc5, |s, &b| {
        (s ^ u32::from(b)).wrapping_mul(0x01000193)
    })
}

pub(super) fn encode(io: &mut impl ModelIo, end: u64, layout: vision::DownLayout) -> Result<()> {
    let mut h = [0; 4];
    io.read(1, 8, &mut h)?;
    let side = u32::from_le_bytes(h) as usize;
    if !valid_side(side) || io.len(1)? != (12 + side * side * 3) as u64 {
        return Err(Error::Shape);
    }
    let mut rgb = zeros(side * side * 3)?;
    io.read(1, 12, &mut rgb)?;
    let key = fingerprint(&rgb);
    let mut rows = vision::run(io, rgb, side, end, layout)?;
    io.phase(c"cache.write");
    let count = rows.len() / DIM;
    for f in &mut rows {
        if !f.is_finite() {
            return Err(Error::Format);
        }
        *f = f32::from_bits(f.to_bits().to_le());
    }
    let bytes = bytemuck::cast_slice(&rows);
    let mut header = [0; HEADER];
    header[..8].copy_from_slice(b"SMFEAT01");
    header[8..16].copy_from_slice(&MODEL_TAG);
    for (dst, value) in header[16..].chunks_exact_mut(4).zip([
        side as u32,
        count as u32,
        DIM as u32,
        key,
        fingerprint(bytes),
    ]) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
    io.write(2, 0, &header)?;
    io.write(2, HEADER as u64, bytes)
}

pub(super) fn load(io: &mut impl ModelIo, side: usize, key: u32) -> Result<Vec<f32>> {
    io.phase(c"cache.read");
    let mut header = [0; HEADER];
    io.read(CACHE_FILE, 0, &mut header)?;
    let word = |i| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
    let count = (side / 64).pow(2);
    if &header[..8] != b"SMFEAT01"
        || header[8..16] != MODEL_TAG
        || word(16) as usize != side
        || word(20) as usize != count
        || word(24) as usize != DIM
        || word(28) != key
        || io.len(CACHE_FILE)? != (HEADER + count * DIM * 4) as u64
    {
        return Err(Error::Format);
    }
    let mut rows: Vec<f32> = zeros(count * DIM)?;
    let bytes = bytemuck::cast_slice_mut(&mut rows);
    io.read(CACHE_FILE, HEADER as u64, bytes)?;
    if fingerprint(bytes) != word(32) {
        return Err(Error::Format);
    }
    for f in &mut rows {
        *f = f32::from_bits(u32::from_le(f.to_bits()));
        if !f.is_finite() {
            return Err(Error::Format);
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A cached query must get all visual values from its dedicated feature file.
    struct Cache(Vec<u8>);
    impl ModelIo for Cache {
        fn len(&mut self, id: u32) -> Result<u64> {
            assert_eq!(id, CACHE_FILE);
            Ok(self.0.len() as u64)
        }
        fn read(&mut self, id: u32, offset: u64, out: &mut [u8]) -> Result<()> {
            assert_eq!(id, CACHE_FILE);
            let start = offset as usize;
            out.copy_from_slice(self.0.get(start..start + out.len()).ok_or(Error::Io)?);
            Ok(())
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
            panic!("a cached query wrote its features")
        }
    }

    #[test]
    fn cached_rows_preserve_bits_and_reject_wrong_image_or_corrupt_payload() {
        let values: Vec<_> = (0..DIM).map(|i| (i as f32 - 99.) / 7.).collect();
        let bytes: Vec<_> = values.iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut file = Vec::from(&b"SMFEAT01"[..]);
        file.extend_from_slice(&MODEL_TAG);
        for value in [64u32, 1, DIM as u32, 17, fingerprint(&bytes)] {
            file.extend_from_slice(&value.to_le_bytes());
        }
        file.extend_from_slice(&bytes);
        let mut cache = Cache(file);
        assert_eq!(load(&mut cache, 64, 17).unwrap(), values);
        assert_eq!(load(&mut cache, 64, 18), Err(Error::Format));
        assert_eq!(load(&mut cache, 128, 17), Err(Error::Format));
        cache.0[HEADER + 4] ^= 1;
        assert_eq!(load(&mut cache, 64, 17), Err(Error::Format));
        cache.0.pop();
        assert_eq!(load(&mut cache, 64, 17), Err(Error::Format));
    }
}
