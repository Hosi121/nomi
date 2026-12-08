use alloc::{string::String, vec, vec::Vec};
use nomi_model_io::{Error, ModelIo};

pub(crate) struct Archive {
    entries: Vec<(String, u64, u32)>,
    binary16_weights: bool,
}

impl Archive {
    pub fn open(io: &mut impl ModelIo) -> Result<Self, Error> {
        let total = io.len(0)?;
        let mut header = [0; 12];
        io.read(0, 0, &mut header)?;
        let count = u32::from_le_bytes(header[8..].try_into().unwrap()) as usize;
        let binary16_weights = match &header[..8] {
            b"NWHISP01" => false,
            b"NWHISP02" => true,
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
        })
    }

    pub fn region(&self, name: &str) -> Result<(u64, usize), Error> {
        self.entries
            .iter()
            .find(|(n, _, _)| n == name)
            .map(|(_, offset, bytes)| (*offset, *bytes as usize))
            .ok_or(Error::Format)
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
    pub fn read(self, io: &mut impl ModelIo, first: usize, out: &mut [f32]) -> Result<(), Error> {
        if !self.half {
            return read_floats(io, 0, self.offset + (first * 4) as u64, out);
        }
        // Read into the first half of the destination. Expanding backwards
        // means a newly written FP32 never overwrites an unread binary16.
        let count = out.len();
        let words = bytemuck::cast_slice_mut::<f32, u16>(out);
        io.read(
            0,
            self.offset + (first * 2) as u64,
            bytemuck::cast_slice_mut(&mut words[..count]),
        )?;
        for i in (0..count).rev() {
            let bits = widen(words[i]);
            words[2 * i] = bits as u16;
            words[2 * i + 1] = (bits >> 16) as u16;
        }
        Ok(())
    }
}

fn widen(bits: u16) -> u32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let magnitude = u32::from(bits & 0x7fff);
    let value = match magnitude {
        0 => 0,
        1..=0x03ff => {
            // A binary16 subnormal has value magnitude * 2^-24.
            let top = 31 - magnitude.leading_zeros();
            ((103 + top) << 23) | ((magnitude << (23 - top)) & 0x7f_ffff)
        }
        0x7c00.. => 0x7f80_0000 | ((magnitude & 0x03ff) << 13),
        _ => (magnitude << 13) + 0x3800_0000,
    };
    sign | value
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

#[cfg(test)]
mod tests {
    #[test]
    fn half_to_float() {
        for (bits, expected) in [
            (0x0000, 0),
            (0x8000, 0x8000_0000),
            (1, 0x3380_0000),
            (0x8001, 0xb380_0000),
            (0x03ff, 0x387f_c000),
            (0x0400, 0x3880_0000),
            (0x3c00, 0x3f80_0000),
            (0xbc00, 0xbf80_0000),
            (0x7bff, 0x477f_e000),
            (0x7c00, 0x7f80_0000),
            (0xfc00, 0xff80_0000),
            (0x7e01, 0x7fc0_2000),
        ] {
            assert_eq!(super::widen(bits), expected);
        }
    }
}
