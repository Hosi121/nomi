//! Lossless storage for one SD-backed audio head. Move the sign bit to
//! the bottom, then subtract a fixed exponent bias. For both signs, all
//! high bytes in 0x3a..=0x41 (ignoring sign) now fit in 28 bits. The high
//! nibbles of seven words hold the eighth. An outlier keeps its original
//! high byte and its position in a small in-memory patch list. If the
//! list would be large, write the original head instead.
use super::{Error, HEAD, HEADS, LAYERS, ModelIo, POSITIONS, Vec};
use crate::archive::write_floats;

const ELEMENTS: usize = HEAD * POSITIONS;
const CODED: usize = ELEMENTS / 8 * 7;
const ON_DISK: usize = CODED.next_multiple_of(512 / 4);
const MASK: u32 = (1 << 28) - 1;
const BASE: u32 = 0x7400_0000;
const MAX_PATCHES: usize = 512;
const _: () = {
    assert!(ELEMENTS.is_multiple_of(8) && ELEMENTS < 1 << 24);
    assert!(ON_DISK < ELEMENTS);
};

#[inline]
fn code(x: u32) -> u32 {
    x.rotate_left(1).wrapping_sub(BASE)
}

#[inline]
fn value(x: u32) -> u32 {
    ((x & MASK) + BASE).rotate_right(1)
}

fn encode(bits: &mut [u32]) -> Option<Vec<u32>> {
    debug_assert_eq!(bits.len(), ELEMENTS);
    // Do not modify the matrix before all exceptions can be represented.
    let mut patches = Vec::new();
    for (index, &word) in bits.iter().enumerate() {
        if code(word) > MASK {
            if patches.len() == MAX_PATCHES || patches.try_reserve(1).is_err() {
                return None;
            }
            patches.push((word & 0xff00_0000) | index as u32);
        }
    }
    let (data, tail) = bits.split_at_mut(CODED);
    for (group, &extra) in data.as_chunks_mut::<7>().0.iter_mut().zip(tail.iter()) {
        let extra = code(extra);
        for (i, p) in group.iter_mut().enumerate() {
            *p = (code(*p) & MASK) | ((extra >> (4 * i)) << 28);
        }
    }
    tail[..ON_DISK - CODED].fill(0);
    Some(patches)
}

fn decode(bits: &mut [u32], patches: &[u32]) {
    debug_assert_eq!(bits.len(), ELEMENTS);
    let (data, tail) = bits.split_at_mut(CODED);
    for (group, extra) in data.as_chunks_mut::<7>().0.iter_mut().zip(tail) {
        let mut joined = 0;
        for (i, p) in group.iter_mut().enumerate() {
            joined |= (*p >> 28) << (4 * i);
            *p = value(*p);
        }
        *extra = value(joined);
    }
    for &patch in patches {
        let dst = &mut bits[(patch & 0xff_ffff) as usize];
        *dst = (*dst & 0xff_ffff) | (patch & 0xff00_0000);
    }
}

#[derive(Default)]
pub(super) struct Plan {
    files: [Vec<Record>; 2],
}

struct Record {
    offset: u64,
    patches: Option<Vec<u32>>,
}

impl Plan {
    pub(super) fn store(
        &mut self,
        io: &mut impl ModelIo,
        file: u32,
        layer: usize,
        matrix: &mut [f32],
    ) -> Result<(), Error> {
        let records = &mut self.files[(file - 3) as usize];
        if layer == 0 && io.resident_bytes(file).is_none() && io.external_ram_bytes() >= 8 << 20 {
            let _ = records.try_reserve_exact((LAYERS - 1) * HEADS);
        }
        if records.capacity() < (LAYERS - 1) * HEADS {
            return write_floats(io, file, layer as u64 * super::LAYER_BYTES, matrix);
        }
        let mut offset = records
            .last()
            .map_or(0, |last| last.offset + last.bytes() as u64);
        for values in matrix.chunks_exact_mut(ELEMENTS) {
            let bits = bytemuck::cast_slice_mut(values);
            let patches = encode(bits);
            let entry = Record { offset, patches };
            let len = entry.bytes();
            io.write(file, offset, &bytemuck::cast_slice(bits)[..len])?;
            offset += len as u64;
            records.push(entry);
        }
        Ok(())
    }

    #[cfg(feature = "verify-audio")]
    pub(super) fn check(
        &self,
        io: &mut impl ModelIo,
        file: u32,
        layer: usize,
        expected: &[f32],
    ) -> Result<(), Error> {
        // Reload the actual stored bytes, including any direct-file fallback.
        // Compare before attention can hide a difference in an unused key.
        let mut scratch = nomi_model_io::FeatureValues::zeros(ELEMENTS)?;
        for h in 0..HEADS {
            io.phase(c"kv_verify");
            let location = self.head(file, layer, h);
            location.read(io, &mut scratch)?;
            location.expand(&mut scratch);
            let original = &expected[h * ELEMENTS..][..ELEMENTS];
            if bytemuck::cast_slice::<_, u8>(original) != bytemuck::cast_slice::<_, u8>(&scratch) {
                return Err(Error::Format);
            }
        }
        Ok(())
    }

    pub(super) fn head(&self, file: u32, layer: usize, head: usize) -> Location<'_> {
        let index = layer * HEADS + head;
        let record = self.files[(file - 3) as usize].get(index);
        Location {
            file,
            offset: record.map_or((index * ELEMENTS * 4) as u64, |r| r.offset),
            patches: record.and_then(|r| r.patches.as_deref()),
        }
    }
}

impl Record {
    fn bytes(&self) -> usize {
        if self.patches.is_some() {
            ON_DISK * 4
        } else {
            ELEMENTS * 4
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Location<'a> {
    file: u32,
    offset: u64,
    patches: Option<&'a [u32]>,
}

impl Location<'_> {
    fn target(self, values: &mut [f32]) -> &mut [u8] {
        let n = if self.patches.is_some() {
            ON_DISK
        } else {
            ELEMENTS
        };
        bytemuck::cast_slice_mut(&mut values[..n])
    }

    pub(super) fn expand(self, values: &mut [f32]) {
        if let Some(patches) = self.patches {
            decode(bytemuck::cast_slice_mut(values), patches);
        }
    }

    pub(super) fn read(self, io: &mut impl ModelIo, values: &mut [f32]) -> Result<(), Error> {
        io.read(self.file, self.offset, self.target(values))
    }

    pub(super) fn read_while(
        self,
        io: &mut impl ModelIo,
        values: &mut [f32],
        prev: Self,
        count: usize,
        run: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        // Restoring a packed predecessor gives the reader another eight
        // S3 DMA blocks of useful work to overlap. A raw plane has only
        // its reductions, one per query in the causal batch.
        let extra = if prev.patches.is_some() {
            128 * 1024
        } else {
            0
        };
        let prefix = extra + 32 * 1024 * count;
        io.read_staged_while(self.file, self.offset, self.target(values), prefix, run)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn common(i: usize) -> u32 {
        ((i as u32).wrapping_mul(0x9e37_79b9) & MASK)
            .wrapping_add(BASE)
            .rotate_right(1)
    }

    fn check(mut bits: Vec<u32>) -> usize {
        let original = bits.clone();
        let patches = encode(&mut bits).unwrap();
        assert!(bits[CODED..ON_DISK].iter().all(|&x| x == 0));
        bits[ON_DISK..].fill(0xdead_beef);
        decode(&mut bits, &patches);
        assert_eq!(bits, original);
        patches.len()
    }

    #[test]
    fn every_exponent_and_both_sides_of_the_split_round_trip_bitwise() {
        let mut bits: Vec<_> = (0..ELEMENTS).map(common).collect();
        assert_eq!(check(bits.clone()), 0);
        for i in 0..256 {
            let word = (i as u32) << 24 | (bits[i] & 0xff_ffff);
            bits[i] = word;
            bits[ELEMENTS - 1 - i] = word;
        }
        for (i, word) in [
            0,
            0x8000_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0001,
            0xff90_0002,
            0x0000_0001,
            0x807f_ffff,
        ]
        .into_iter()
        .enumerate()
        {
            bits[CODED - 4 + i] = word;
        }
        assert_eq!(check(bits), 2 * (256 - 16) + 8);
    }

    #[test]
    fn too_many_exceptions_leave_the_entire_head_untouched() {
        let mut bits: Vec<_> = (0..ELEMENTS).map(common).collect();
        bits[..MAX_PATCHES].fill(0x8000_0000);
        assert_eq!(check(bits.clone()), MAX_PATCHES);
        bits[ELEMENTS - 1] = 1;
        let original = bits.clone();
        assert!(encode(&mut bits).is_none());
        assert_eq!(bits, original);
    }

    #[test]
    fn raw_and_packed_heads_have_independent_offsets_and_reusable_planes() {
        use crate::test_io::Memory;
        let mut io = Memory {
            files: core::array::from_fn(|_| Vec::new()),
        };
        let mut plan = Plan::default();
        for layer in 0..LAYERS - 1 {
            for file in [3, 4] {
                let head = |h: usize| (h + file as usize + layer).is_multiple_of(3);
                let mut src: Vec<_> = (0..HEADS * ELEMENTS)
                    .map(|i| {
                        if head(i / ELEMENTS) {
                            i as u32
                        } else {
                            common(i + layer + file as usize)
                        }
                    })
                    .collect();
                src[CODED + 1] = 0x7fc0_0001;
                let mut matrix = src.clone();
                plan.store(&mut io, file, layer, bytemuck::cast_slice_mut(&mut matrix))
                    .unwrap();
                #[cfg(feature = "verify-audio")]
                {
                    let expected = bytemuck::cast_slice(&src);
                    plan.check(&mut io, file, layer, expected).unwrap();
                    let offset = plan.head(file, layer, HEADS - 1).offset as usize + 37;
                    io.files[file as usize][offset] ^= 1;
                    assert_eq!(
                        plan.check(&mut io, file, layer, expected),
                        Err(Error::Format)
                    );
                    io.files[file as usize][offset] ^= 1;
                }
                let mut buf = vec![0xffffffffu32; ELEMENTS];
                for h in 0..HEADS {
                    let record = plan.head(file, layer, h);
                    assert_eq!(record.patches.is_none(), head(h));
                    let dst = bytemuck::cast_slice_mut(&mut buf);
                    record.read(&mut io, dst).unwrap();
                    record.expand(dst);
                    assert_eq!(&buf, &src[h * ELEMENTS..][..ELEMENTS]);
                }
                assert_eq!(
                    io.files[file as usize].len(),
                    (layer + 1) * (2 * ELEMENTS + 4 * ON_DISK) * 4
                );
            }
        }
    }
}
