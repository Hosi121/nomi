//! A prompt has at most four rows. Keep repeated matrices in their original
//! binary16 representation, or consume each tile during the following read.
use alloc::{format, vec, vec::Vec};
use nomi::conv::{self, PlaneExecutor, SerialPlanes};
use nomi_model_io::{Error, ModelIo, binary16::widen};

use crate::{
    D, FF,
    archive::Archive,
    layers::{Linear, Norm, add, gelu, transpose},
};

// After the audio stage, a cross-attention head needs two 384,000-byte
// planes. A long self-attention step needs the history plus two head planes.
// Leave a contiguous MiB for either path and its temporary buffers.
const TEMPORARY: usize = 1 << 20;
const HALF_VALUES: usize = 1 << 16;

pub(super) struct State {
    resident: Vec<(u64, Vec<u16>)>,
    remaining: usize,
    table: Vec<f32>,
    pub(super) history: Vec<f32>,
}

impl State {
    pub(super) fn new(archive: &Archive, io: &impl ModelIo) -> Self {
        // Scratch deducted its reservations. The six MiB include the last
        // audio K/V pair, the prefix and temporary storage. Charge a separate
        // 256 KiB for the optional binary16 conversion table.
        let remaining = io
            .external_ram_bytes()
            .saturating_sub((6 << 20) + HALF_VALUES * 4);
        // Keep a prefix of the history and spill only a long suffix.
        // The saved memory can retain multiple frequently used matrices.
        let mut history = Vec::new();
        let entries = 32 * crate::LAYERS * 2 * D;
        if io.largest_external_block() >= TEMPORARY + 4 * entries
            && history.try_reserve_exact(entries).is_ok()
        {
            history.resize(entries, 0.);
        }
        Self {
            resident: Vec::new(),
            history,
            table: if archive.binary16_weights && !conv::POINTWISE_FMA {
                lookup(io)
            } else {
                Vec::new()
            },
            remaining,
        }
    }

    pub(super) fn linear(
        &mut self,
        archive: &Archive,
        io: &mut impl ModelIo,
        name: &str,
        [input, output]: [usize; 2],
        x: &[f32],
    ) -> Result<Vec<f32>, Error> {
        let elements = input * output;
        let weight = archive.tensor(&format!("{name}.weight"), elements)?;
        let Some(start) = weight.half_offset().filter(|_| !conv::POINTWISE_FMA) else {
            return Linear::load(archive, io, name, input, output)?.run(x, io.planes());
        };
        let biases = if name.ends_with(".key") {
            vec![0.; output]
        } else {
            archive.floats(io, &format!("{name}.bias"), output)?
        };
        let positions = x.len() / input;
        let mut y = vec![0.; positions * output];
        // Lay out the prompts as [feature, token]. Each row of weights
        // then reads adjacent activations in the original feature order.
        let transposed;
        let x = if positions > 1 {
            transposed = transpose(x, input);
            &transposed[..]
        } else {
            x
        };
        let source = Projection {
            table: &self.table,
            x,
            biases: &biases,
            positions,
            input,
        };
        if let Some((_, values)) = self.resident.iter().find(|(at, _)| *at == start) {
            source.run(values, &mut y, io.planes());
        } else {
            let bytes = elements * 2;
            let mut values = Vec::new();
            if bytes <= self.remaining
                && io.largest_external_block() >= bytes + TEMPORARY
                && values.try_reserve_exact(elements).is_ok()
            {
                values.resize_with(elements, u16::default);
                io.read(0, start, bytemuck::cast_slice_mut(&mut values))?;
                source.run(&values, &mut y, io.planes());
                self.resident.push((start, values));
                self.remaining -= bytes;
            } else {
                source.stream(io, start, &mut y)?;
            }
        }
        Ok(if positions == 1 {
            y
        } else {
            transpose(&y, positions)
        })
    }

    pub(super) fn mlp(
        &mut self,
        archive: &Archive,
        io: &mut impl ModelIo,
        block: &str,
        x: &mut [f32],
    ) -> Result<(), Error> {
        let mut normalized = x.to_vec();
        Norm::load(archive, io, &format!("{block}.mlp_ln"))?.apply(&mut normalized);
        let mut activated =
            self.linear(archive, io, &format!("{block}.mlp.0"), [D, FF], &normalized)?;
        gelu(io, &mut activated);
        let delta = self.linear(archive, io, &format!("{block}.mlp.2"), [FF, D], &activated)?;
        add(x, &delta);
        Ok(())
    }
}

fn lookup(io: &impl ModelIo) -> Vec<f32> {
    let mut table = Vec::new();
    if io.largest_external_block() >= TEMPORARY + HALF_VALUES * 4
        && table.try_reserve_exact(HALF_VALUES).is_ok()
    {
        table.extend((0..=u16::MAX).map(|bits| f32::from_bits(widen(bits))));
    }
    table
}

struct Projection<'a> {
    table: &'a [f32],
    x: &'a [f32], // [input, positions]
    biases: &'a [f32],
    positions: usize,
    input: usize,
}

impl Projection<'_> {
    fn run(&self, weights: &[u16], y: &mut [f32], planes: &dyn PlaneExecutor) {
        match self.positions {
            1 => self.rows::<1>(weights, y, planes),
            2 => self.rows::<2>(weights, y, planes),
            3 => self.rows::<3>(weights, y, planes),
            4 => self.rows::<4>(weights, y, planes),
            _ => unreachable!(),
        }
    }

    fn rows<const N: usize>(&self, weights: &[u16], y: &mut [f32], planes: &dyn PlaneExecutor) {
        if let Ok(table) = <&[f32; HALF_VALUES]>::try_from(self.table) {
            self.accumulate::<N>(weights, y, planes, |bits| table[bits as usize]);
        } else {
            self.accumulate::<N>(weights, y, planes, |bits| f32::from_bits(widen(bits)));
        }
    }

    fn accumulate<const N: usize>(
        &self,
        weights: &[u16],
        y: &mut [f32],
        planes: &dyn PlaneExecutor,
        decode: impl Fn(u16) -> f32 + Sync,
    ) {
        let input = self.input;
        planes.for_each(y, N, self.x.len(), &mut || {}, &|row, out| {
            let mut sums = [self.biases[row]; N];
            for (x, &bits) in self
                .x
                .as_chunks::<N>()
                .0
                .iter()
                .zip(&weights[row * input..][..input])
            {
                let w = decode(bits);
                for (sum, &v) in sums.iter_mut().zip(x) {
                    *sum += w * v;
                }
            }
            out.copy_from_slice(&sums);
        });
    }

    fn stream(&self, io: &mut impl ModelIo, start: u64, y: &mut [f32]) -> Result<(), Error> {
        let rows = 32 * D / self.input;
        let count = self.biases.len();
        let elements = rows * self.input;
        let mut weights = vec![0u16; elements];
        let mut next = vec![0u16; elements];
        let size = |at: usize| (count - at).min(rows) * self.input;
        io.read(0, start, bytemuck::cast_slice_mut(&mut weights[..size(0)]))?;
        for (i, out) in y.chunks_mut(rows * self.positions).enumerate() {
            let at = i * rows;
            let group = Projection {
                biases: &self.biases[at..],
                ..*self
            };
            let after = at + rows;
            if after < count {
                let offset = start + (after * self.input * 2) as u64;
                // A binary16 tile leaves less work to overlap than a full
                // audio head. Return to a direct read after the first burst.
                io.read_staged_while(
                    0,
                    offset,
                    bytemuck::cast_slice_mut(&mut next[..size(after)]),
                    16 * 1024,
                    &mut || {
                        group.run(&weights, out, &SerialPlanes);
                    },
                )?;
                core::mem::swap(&mut weights, &mut next);
            } else {
                group.run(&weights, out, io.planes());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_io::Memory;

    #[test]
    #[ignore = "requires the trained archive at NOMI_WHISPER_MODEL"]
    fn every_decoder_projection_matches_the_expanded_matrix() {
        let mut io = Memory::trained(false);
        let archive = Archive::open(&mut io).unwrap();
        let mut cached = State::new(&archive, &io);
        let mut streamed = State {
            resident: Vec::new(),
            remaining: 0,
            table: lookup(&io),
            history: Vec::new(),
        };
        for (suffix, input, output) in [
            ("attn.key", D, D),
            ("attn.query", D, D),
            ("cross_attn.out", D, D),
            ("mlp.0", D, FF),
            ("mlp.2", FF, D),
        ] {
            let name = format!("decoder.blocks.0.{suffix}");
            let full = Linear::load(&archive, &mut io, &name, input, output).unwrap();
            for n in 1..=4 {
                let x: Vec<_> = (0..n * input)
                    .map(|i| (i * 541 % 313) as f32 / 19. - 7.)
                    .collect();
                let expected = full.run(&x, io.planes()).unwrap();
                for weights in [&mut cached, &mut streamed] {
                    let actual = weights
                        .linear(&archive, &mut io, &name, [input, output], &x)
                        .unwrap();
                    assert_eq!(actual.len(), expected.len());
                    for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{name} {n} at {i}");
                    }
                }
            }
        }
        if !conv::POINTWISE_FMA
            && archive
                .tensor("decoder.blocks.0.attn.key.weight", D * D)
                .unwrap()
                .half_offset()
                .is_some()
        {
            assert_eq!(cached.resident.len(), 5);
        }
        assert!(streamed.resident.is_empty());
    }

    struct File {
        bytes: Vec<u8>,
        calls: usize,
        fail: bool,
    }
    impl ModelIo for File {
        fn len(&mut self, _: u32) -> Result<u64, Error> {
            Ok(self.bytes.len() as u64)
        }
        fn read(&mut self, id: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
            assert_eq!(id, 0);
            let i = offset as usize;
            out.copy_from_slice(&self.bytes[i..i + out.len()]);
            Ok(())
        }
        fn read_while(
            &mut self,
            id: u32,
            offset: u64,
            out: &mut [u8],
            f: &mut (dyn FnMut() + Send),
        ) -> Result<(), Error> {
            self.calls += 1;
            f();
            if self.fail {
                return Err(Error::Io);
            }
            self.read(id, offset, out)
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<(), Error> {
            unreachable!()
        }
    }

    #[test]
    fn streamed_tail_and_failed_prefetch() {
        let input = D;
        let count = 67;
        let words: Vec<u16> = (0..count * input)
            .map(|i| ((47 * i) % 0x7c00) as u16)
            .collect();
        let mut io = File {
            bytes: vec![9; 11],
            calls: 0,
            fail: false,
        };
        io.bytes.extend_from_slice(bytemuck::cast_slice(&words));
        for n in 1..=4 {
            let x: Vec<_> = (0..n * input)
                .map(|i| (i % 103) as f32 / 81. - 0.75)
                .collect();
            let b: Vec<_> = (0..count).map(|i| i as f32 + 0.125).collect();
            let table = lookup(&io);
            let transposed = transpose(&x, input);
            let projection = Projection {
                table: &table,
                x: &transposed,
                biases: &b,
                positions: n,
                input,
            };
            let mut out = vec![f32::NAN; n * count];
            io.calls = 0;
            io.fail = false;
            projection.stream(&mut io, 11, &mut out).unwrap();
            assert_eq!(io.calls, 2);
            for (row, coeffs) in words.chunks_exact(input).enumerate() {
                for (t, values) in x.chunks_exact(input).enumerate() {
                    let exact = coeffs
                        .iter()
                        .zip(values)
                        .fold(b[row], |s, (&w, &v)| s + f32::from_bits(widen(w)) * v);
                    assert_eq!(out[row * n + t].to_bits(), exact.to_bits());
                }
            }
            let plain = Projection {
                table: &[],
                ..projection
            };
            let mut from_bits = vec![0.; out.len()];
            plain.run(&words, &mut from_bits, &SerialPlanes);
            assert_eq!(out, from_bits);
            io.fail = true;
            assert_eq!(projection.stream(&mut io, 11, &mut out), Err(Error::Io));
            assert_eq!(io.calls, 3);
        }
    }
}
