use alloc::{string::String, vec, vec::Vec};
use nomi_model_io::{Error, ModelIo};

#[derive(Clone, Copy)]
pub(super) enum EmbeddingLayout {
    Dense,
    Split,
    Intervals,
}

pub(crate) struct Archive {
    entries: Vec<(String, u64, u32)>,
    pub(super) binary16_weights: bool,
    pub(super) embedding: EmbeddingLayout,
}

impl Archive {
    pub fn open(io: &mut impl ModelIo) -> Result<Self, Error> {
        let total = io.len(0)?;
        let mut header = [0; 12];
        io.read(0, 0, &mut header)?;
        let count = u32::from_le_bytes(header[8..].try_into().unwrap()) as usize;
        let (binary16_weights, embedding) = match &header[..8] {
            b"NWHISP01" => (false, EmbeddingLayout::Dense),
            b"NWHISP02" => (true, EmbeddingLayout::Dense),
            b"NWHISP03" => (true, EmbeddingLayout::Split),
            b"NWHISP04" => (true, EmbeddingLayout::Intervals),
            _ => return Err(Error::Format),
        };
        if !(1..=512).contains(&count) {
            return Err(Error::Format);
        }
        let mut records = vec![0; count * 72];
        io.read(0, 12, &mut records)?;
        let mut entries = Vec::with_capacity(count);
        let mut next = 12 + records.len() as u64;
        for entry in records.chunks_exact(72) {
            let end = entry[..64]
                .iter()
                .position(|&b| b == 0)
                .ok_or(Error::Format)?;
            let name = core::str::from_utf8(&entry[..end]).map_err(|_| Error::Format)?;
            let start = u32::from_le_bytes(entry[64..68].try_into().unwrap()) as u64;
            let size = u32::from_le_bytes(entry[68..72].try_into().unwrap());
            if start != next || name.is_empty() || entries.iter().any(|(n, _, _)| n == name) {
                return Err(Error::Format);
            }
            next += u64::from(size);
            entries.push((String::from(name), start, size));
        }
        if next != total {
            return Err(Error::Format);
        }
        Ok(Self {
            entries,
            binary16_weights,
            embedding,
        })
    }

    pub fn optional_region(&self, name: &str) -> Option<(u64, usize)> {
        self.entries
            .iter()
            .find(|(n, _, _)| n == name)
            .map(|(_, offset, bytes)| (*offset, *bytes as usize))
    }

    pub fn region(&self, name: &str) -> Result<(u64, usize), Error> {
        self.optional_region(name).ok_or(Error::Format)
    }

    pub fn array(&self, name: &str, len: usize) -> Result<u64, Error> {
        let (start, bytes) = self.region(name)?;
        if bytes != len * 4 {
            return Err(Error::Shape);
        }
        Ok(start)
    }

    pub fn tensor(&self, name: &str, len: usize) -> Result<Tensor, Error> {
        let (offset, bytes) = self.region(name)?;
        // The mel filterbank comes from the reference package's FP32 asset.
        let half = self.binary16_weights && name != "mel";
        if bytes != len * if half { 2 } else { 4 } {
            return Err(Error::Shape);
        }
        Ok(Tensor { offset, half })
    }

    pub fn floats(&self, io: &mut impl ModelIo, name: &str, len: usize) -> Result<Vec<f32>, Error> {
        let tensor = self.tensor(name, len)?;
        let mut values = vec![0.; len];
        tensor.read(io, 0, &mut values)?;
        Ok(values)
    }
}

#[derive(Clone, Copy)]
pub struct Tensor {
    offset: u64,
    half: bool,
}

impl Tensor {
    pub(super) fn half_offset(self) -> Option<u64> {
        self.half.then_some(self.offset)
    }

    pub fn read(self, io: &mut impl ModelIo, first: usize, out: &mut [f32]) -> Result<(), Error> {
        if !self.half {
            return read_floats(io, 0, self.offset + (first * 4) as u64, out);
        }
        nomi_model_io::binary16::read(io, 0, self.offset + (first * 2) as u64, out)
    }
}

pub fn read_floats(
    io: &mut impl ModelIo,
    file: u32,
    start: u64,
    out: &mut [f32],
) -> Result<(), Error> {
    io.read(file, start, bytemuck::cast_slice_mut(out))
}

pub fn write_floats(
    io: &mut impl ModelIo,
    file: u32,
    start: u64,
    values: &[f32],
) -> Result<(), Error> {
    io.write(file, start, bytemuck::cast_slice(values))
}
