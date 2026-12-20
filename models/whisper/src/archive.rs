use alloc::{string::String, vec, vec::Vec};
use nomi_model_io::{Error, ModelIo};

pub(super) mod packed;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Weights {
    Float,
    Half,
    Packed15,
}

#[derive(Clone, Copy)]
pub(super) enum EmbeddingLayout {
    Dense,
    Split,
    Intervals,
}

pub(crate) struct Archive {
    entries: Vec<(String, u64, u32)>,
    pub(super) weights: Weights,
    pub(super) embedding: EmbeddingLayout,
}

impl Archive {
    pub fn open(io: &mut impl ModelIo) -> Result<Self, Error> {
        let total = io.len(0)?;
        let mut header = [0; 12];
        io.read(0, 0, &mut header)?;
        let count = u32::from_le_bytes(header[8..].try_into().unwrap()) as usize;
        let (weights, embedding) = match &header[..8] {
            b"NWHISP01" => (Weights::Float, EmbeddingLayout::Dense),
            b"NWHISP02" => (Weights::Half, EmbeddingLayout::Dense),
            b"NWHISP03" => (Weights::Half, EmbeddingLayout::Split),
            b"NWHISP04" => (Weights::Half, EmbeddingLayout::Intervals),
            b"NWHISP05" => (Weights::Packed15, EmbeddingLayout::Intervals),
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
            weights,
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
        let weights = match self.weights {
            Weights::Float => Weights::Float,
            _ if name == "mel" => Weights::Float,
            Weights::Packed15 if packed::matrix(name) => Weights::Packed15,
            _ => Weights::Half,
        };
        let size = match weights {
            Weights::Float => len.checked_mul(4),
            Weights::Half => len.checked_mul(2),
            Weights::Packed15 if len.is_multiple_of(16) => (len / 16).checked_mul(30),
            Weights::Packed15 => None,
        };
        if size != Some(bytes) {
            return Err(Error::Shape);
        }
        Ok(Tensor { offset, weights })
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
    weights: Weights,
}

impl Tensor {
    pub(super) fn half_offset(self) -> Option<u64> {
        (self.weights != Weights::Float).then_some(self.offset)
    }

    pub(super) fn packed(self) -> bool {
        self.weights == Weights::Packed15
    }

    pub fn read(self, io: &mut impl ModelIo, first: usize, out: &mut [f32]) -> Result<(), Error> {
        match self.weights {
            Weights::Float => read_floats(io, 0, self.offset + (first * 4) as u64, out),
            Weights::Half => {
                nomi_model_io::binary16::read(io, 0, self.offset + (first * 2) as u64, out)
            }
            Weights::Packed15 => packed::read(io, self.offset, first, out),
        }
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
