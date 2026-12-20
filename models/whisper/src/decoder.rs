//! Retain recurring matrices in the archive encoding, or consume a tile
//! during the following read. Share each tile across verified proposals.
use alloc::{format, vec, vec::Vec};
use nomi::conv::{self, PlaneExecutor, SerialPlanes};
use nomi_model_io::{Error, FeatureValues, ModelIo, binary16::widen};

use crate::{
    D, FF,
    archive::{Archive, Weights, packed},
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
        // 128 or 256 KiB for the optional conversion table.
        let remaining = io
            .external_ram_bytes()
            .saturating_sub((6 << 20) + table_len(archive.weights) * 4);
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
            table: if archive.weights != Weights::Float && !conv::POINTWISE_FMA {
                lookup(io, archive.weights)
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
            packed: weight.packed(),
            table: &self.table,
            x,
            biases: &biases,
            positions,
            input,
        };
        if let Some((_, values)) = self.resident.iter().find(|(at, _)| *at == start) {
            source.run(values, &mut y, io.planes(), &mut source.scratch())?;
        } else {
            let elements = source.words_per_row() * output;
            let bytes = elements * 2;
            let mut values = Vec::new();
            if bytes <= self.remaining
                && io.largest_external_block() >= bytes + TEMPORARY
                && values.try_reserve_exact(elements).is_ok()
            {
                values.resize_with(elements, u16::default);
                io.read(0, start, bytemuck::cast_slice_mut(&mut values))?;
                source.run(&values, &mut y, io.planes(), &mut source.scratch())?;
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

fn table_len(weights: Weights) -> usize {
    if weights == Weights::Packed15 {
        packed::VALUES
    } else {
        HALF_VALUES
    }
}

fn lookup(io: &impl ModelIo, weights: Weights) -> Vec<f32> {
    let mut table = Vec::new();
    let packed = weights == Weights::Packed15;
    let count = table_len(weights);
    if io.largest_external_block() >= TEMPORARY + count * 4
        && table.try_reserve_exact(count).is_ok()
    {
        table.extend((0..count).map(|code| {
            let word = if packed {
                packed::bits(code as u16)
            } else {
                code as u16
            };
            f32::from_bits(widen(word))
        }));
    }
    table
}

struct Projection<'a> {
    packed: bool,
    table: &'a [f32],
    x: &'a [f32], // [input, positions]
    biases: &'a [f32],
    positions: usize,
    input: usize,
}

impl Projection<'_> {
    fn words_per_row(&self) -> usize {
        if self.packed {
            self.input / 16 * 15
        } else {
            self.input
        }
    }

    // Use the ordered CHW kernel when a longer batch amortizes expanding
    // a tile. Reuse the same 48 KiB while prefetching the next weights.
    fn scratch(&self) -> FeatureValues {
        if self.positions > 4 && !conv::POINTWISE_FMA {
            FeatureValues::zeros(32 * D).unwrap_or_default()
        } else {
            FeatureValues::default()
        }
    }

    fn run(
        &self,
        weights: &[u16],
        y: &mut [f32],
        planes: &dyn PlaneExecutor,
        tile: &mut [f32],
    ) -> Result<(), Error> {
        match self.positions {
            1 => self.rows::<1>(weights, y, planes),
            2 => self.rows::<2>(weights, y, planes),
            3 => self.rows::<3>(weights, y, planes),
            4 => self.rows::<4>(weights, y, planes),
            _ => return self.project(weights, y, planes, tile),
        }
        Ok(())
    }

    fn expand(&self, words: &[u16], values: &mut [f32]) {
        let decode = |code: u16| {
            if self.table.is_empty() {
                let word = if self.packed {
                    packed::bits(code)
                } else {
                    code
                };
                f32::from_bits(widen(word))
            } else {
                self.table[usize::from(code)]
            }
        };
        if self.packed {
            for (src, dst) in words
                .as_chunks::<15>()
                .0
                .iter()
                .zip(values.as_chunks_mut::<16>().0)
            {
                packed::visit(src, |i, code| dst[i] = decode(code));
            }
        } else {
            for (&word, dst) in words.iter().zip(values) {
                *dst = decode(word);
            }
        }
    }

    fn project(
        &self,
        weights: &[u16],
        y: &mut [f32],
        planes: &dyn PlaneExecutor,
        tile: &mut [f32],
    ) -> Result<(), Error> {
        let stride = self.words_per_row();
        if tile.is_empty() {
            // Fall back to one group of 16 features on the stack. This
            // keeps a single ordered loop for all the long batch widths.
            let width = if self.packed { 15 } else { 16 };
            planes.for_each(y, self.positions, self.x.len(), &mut || {}, &|row, out| {
                out.fill(self.biases[row]);
                let mut values = [0.; 16];
                let mut input = self.x.chunks_exact(self.positions);
                for words in weights[row * stride..][..stride].chunks_exact(width) {
                    self.expand(words, &mut values);
                    for (&w, x) in values.iter().zip(&mut input) {
                        for (sum, &v) in out.iter_mut().zip(x) {
                            *sum += w * v;
                        }
                    }
                }
            });
            return Ok(());
        }
        let rows = tile.len() / self.input;
        for ((words, biases), out) in weights
            .chunks(rows * stride)
            .zip(self.biases.chunks(rows))
            .zip(y.chunks_mut(rows * self.positions))
        {
            let values = &mut tile[..biases.len() * self.input];
            self.expand(words, values);
            for (&bias, dst) in biases.iter().zip(out.chunks_exact_mut(self.positions)) {
                dst.fill(bias);
            }
            conv::accumulate_pointwise(self.x, values, out, self.positions, planes)
                .map_err(|_| Error::Shape)?;
        }
        Ok(())
    }

    fn rows<const N: usize>(&self, weights: &[u16], y: &mut [f32], planes: &dyn PlaneExecutor) {
        if self.packed {
            if let Ok(table) = <&[f32; packed::VALUES]>::try_from(self.table) {
                self.compact::<N>(weights, y, planes, |code| table[code as usize]);
            } else {
                self.compact::<N>(weights, y, planes, |code| {
                    f32::from_bits(widen(packed::bits(code)))
                });
            }
        } else if let Ok(table) = <&[f32; HALF_VALUES]>::try_from(self.table) {
            self.accumulate::<N>(weights, y, planes, |bits| table[bits as usize]);
        } else {
            self.accumulate::<N>(weights, y, planes, |bits| f32::from_bits(widen(bits)));
        }
    }

    fn compact<const N: usize>(
        &self,
        weights: &[u16],
        y: &mut [f32],
        planes: &dyn PlaneExecutor,
        decode: impl Fn(u16) -> f32 + Sync,
    ) {
        let width = self.words_per_row();
        planes.for_each(y, N, self.x.len(), &mut || {}, &|row, out| {
            let mut sums = [self.biases[row]; N];
            let rows = self.x.as_chunks::<N>().0.as_chunks::<16>().0;
            for (line, x) in weights[row * width..][..width]
                .as_chunks::<15>()
                .0
                .iter()
                .zip(rows)
            {
                packed::visit(line, |i, code| {
                    let w = decode(code);
                    for (sum, &v) in sums.iter_mut().zip(&x[i]) {
                        *sum += w * v;
                    }
                });
            }
            out.copy_from_slice(&sums);
        });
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
        // One packed 16-row tile is 11,520 bytes. S3 can stage that in a
        // single 16 KiB DMA block after a short alignment read. A second
        // DMA request outlasted the work for one token in the S3 replay.
        let rows = if cfg!(target_arch = "xtensa") && self.packed && self.positions == 1 {
            16 * D / self.input
        } else {
            32 * D / self.input
        };
        let count = self.biases.len();
        let stride = self.words_per_row();
        let elements = rows * stride;
        let mut tile = self.scratch();
        let mut weights = vec![0u16; elements];
        let mut next = vec![0u16; elements];
        let size = |at: usize| (count - at).min(rows) * stride;
        io.read(0, start, bytemuck::cast_slice_mut(&mut weights[..size(0)]))?;
        for (i, out) in y.chunks_mut(rows * self.positions).enumerate() {
            let at = i * rows;
            let group = Projection {
                biases: &self.biases[at..(at + rows).min(count)],
                ..*self
            };
            let after = at + rows;
            if after < count {
                let offset = start + (after * stride * 2) as u64;
                // A multi-token batch can cover the longer packed tile.
                // Limit ordinary rows to a single S3 DMA burst.
                let mut status = Ok(());
                io.read_staged_while(
                    0,
                    offset,
                    bytemuck::cast_slice_mut(&mut next[..size(after)]),
                    if self.packed { elements * 2 } else { 16 * 1024 },
                    &mut || {
                        status = group.run(&weights, out, &SerialPlanes, &mut tile);
                    },
                )?;
                status?;
                core::mem::swap(&mut weights, &mut next);
            } else {
                group.run(&weights[..size(at)], out, io.planes(), &mut tile)?;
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
            table: lookup(&io, archive.weights),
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
            for n in [1, 2, 3, 4, 12, 16, 24] {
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
        for weights in [Weights::Half, Weights::Packed15] {
            for input in [D, FF] {
                check_tail(weights, input);
            }
        }
    }

    fn check_tail(weights: Weights, input: usize) {
        let count = 2 * (32 * D / input) + 3;
        let packed = weights == Weights::Packed15;
        let mut words: Vec<u16> = (0..count * input)
            .map(|i| ((47 * i) % 0x7c00) as u16)
            .collect();
        let mut io = File {
            bytes: vec![9; 11],
            calls: 0,
            fail: false,
        };
        if packed {
            let codes: Vec<_> = words.iter().map(|&x| x & 0x7fff).collect();
            packed::push(&codes, &mut io.bytes);
            for (word, code) in words.iter_mut().zip(codes) {
                *word = packed::bits(code);
            }
        } else {
            io.bytes.extend_from_slice(bytemuck::cast_slice(&words));
        }
        let table = lookup(&io, weights);
        assert_eq!(table.len(), table_len(weights));
        for n in [1, 2, 3, 4, 12, 16, 24] {
            let x: Vec<_> = (0..n * input)
                .map(|i| (i % 103) as f32 / 81. - 0.75)
                .collect();
            let b: Vec<_> = (0..count).map(|i| i as f32 + 0.125).collect();
            let transposed = transpose(&x, input);
            let projection = Projection {
                packed,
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
            let mut encoded = vec![0u16; (io.bytes.len() - 11) / 2];
            bytemuck::cast_slice_mut(&mut encoded).copy_from_slice(&io.bytes[11..]);
            for mut scratch in [plain.scratch(), FeatureValues::default()] {
                from_bits.fill(f32::NAN);
                plain
                    .run(&encoded, &mut from_bits, &SerialPlanes, &mut scratch)
                    .unwrap();
                for (a, b) in out.iter().zip(&from_bits) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            io.fail = true;
            assert_eq!(projection.stream(&mut io, 11, &mut out), Err(Error::Io));
            assert_eq!(io.calls, 3);
        }
    }
}
