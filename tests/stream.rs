mod common;
use nomi::{
    Error,
    llm::{Config, Decoder, Llama, Tensor},
    stream::{Header, Layout, Precision, ReadAt, StreamWeights, layer_tensors, read_cached_tail},
};
use std::cell::Cell;

#[test]
fn resident_tail_reads_only_the_missing_prefix_at_64_bit_offsets() {
    struct Backing(Vec<(u64, usize)>);
    impl ReadAt for Backing {
        fn read_at(&mut self, off: u64, dst: &mut [u8]) -> Result<(), Error> {
            self.0.push((off, dst.len()));
            for (i, value) in dst.iter_mut().enumerate() {
                *value = (off + i as u64) as u8;
            }
            Ok(())
        }
    }

    let start = 1u64 << 32;
    let size = start + 4;
    let tail = [0, 1, 2, 3];
    let mut reader = Backing(Vec::new());
    let mut buf = [0; 4];
    for (off, expected) in [
        (start - 4, [252, 253, 254, 255]),
        (start - 2, [254, 255, 0, 1]),
        (start, tail),
    ] {
        read_cached_tail(&mut reader, size, &tail, off, &mut buf).unwrap();
        assert_eq!(buf, expected);
    }
    read_cached_tail(&mut reader, size, &tail, start + 1, &mut buf[..2]).unwrap();
    assert_eq!(buf[..2], [1, 2]);
    read_cached_tail(&mut reader, size, &tail, size, &mut []).unwrap();
    assert!(read_cached_tail(&mut reader, size, &tail, u64::MAX, &mut buf).is_err());
    assert!(read_cached_tail(&mut reader, size, &tail, size - 1, &mut buf).is_err());
    assert!(read_cached_tail(&mut reader, 3, &tail, 0, &mut buf).is_err());
    assert_eq!(reader.0, [(start - 4, 4), (start - 2, 2)]);

    let mut missing: &[u8] = &[];
    read_cached_tail(&mut missing, 4, &tail, 0, &mut buf).unwrap();
    assert_eq!(buf, tail);
    assert!(read_cached_tail(&mut missing, 5, &tail, 0, &mut buf).is_err());
    read_cached_tail(&mut &tail[..], 4, &[], 0, &mut buf).unwrap();
    assert_eq!(buf, tail);
}

#[test]
fn resident_projection_skips_only_complete_rows_above_four_gib() {
    use nomi::{conv::PlaneExecutor, llm::Weights};

    struct File<'a> {
        header: [u8; 64],
        offset: u64,
        classifier: &'a [u8],
        tail: usize,
        copied: &'a Cell<usize>,
        direct: &'a Cell<usize>,
        shared: &'a Cell<usize>,
        fail: &'a Cell<bool>,
        caller: std::thread::ThreadId,
    }
    impl ReadAt for File<'_> {
        fn read_at(&mut self, position: u64, dst: &mut [u8]) -> Result<(), Error> {
            if position == 0 {
                dst.copy_from_slice(&self.header);
                return Ok(());
            }
            self.copied.set(self.copied.get() + dst.len());
            self.classifier.read_at(position - self.offset, dst)
        }
        fn overlap_reads(&self) -> bool {
            true
        }
        fn read_and_share(
            &mut self,
            position: u64,
            dst: &mut [u8],
            other: &mut (dyn FnMut() + Send),
            here: &mut dyn FnMut(),
        ) -> Result<(), Error> {
            assert_eq!(self.caller, std::thread::current().id());
            self.shared.set(self.shared.get() + 1);
            std::thread::scope(|scope| {
                scope.spawn(other);
                if self.fail.replace(false) {
                    dst.fill(0xff);
                    return Err(Error::ReadFailed);
                }
                self.read_at(position, dst)?;
                here();
                Ok(())
            })
        }
        fn resident_tail(&self) -> Option<(&[u8], &dyn PlaneExecutor)> {
            let start = self.classifier.len() - self.tail;
            Some((&self.classifier[start..], &common::TwoThreads))
        }
        fn resident_progress(&self, bytes: usize) {
            assert_eq!(self.caller, std::thread::current().id());
            self.direct.set(self.direct.get() + bytes);
        }
    }

    for (precision, dim) in [
        (Precision::F32, 34),
        (Precision::Bf16, 34),
        (Precision::W4, 34),
        (Precision::W8, 34),
        (Precision::W4, 64),
        (Precision::W8, 64),
    ] {
        let header = Header {
            config: Config {
                dim,
                hidden: 36,
                layers: 1_000_000,
                heads: 1,
                kv_heads: 1,
                vocab: if dim == 64 && precision == Precision::W4 {
                    43
                } else {
                    7
                },
                max_context: 8,
            },
            precision,
            tied: false,
            qkv_bias: false,
            split_rope: false,
            theta: 10000.,
            epsilon: 1e-5,
        };
        let layout = Layout::new(header).unwrap();
        let r = layout.region(Tensor::Classifier).unwrap();
        assert!(r.offset > u32::MAX as u64);
        let (lanes, unit) = precision.block();
        let stride = r.cols.div_ceil(lanes) * unit;
        let mut data = vec![0; stride * r.rows];
        for (i, block) in data.chunks_exact_mut(unit).enumerate() {
            let scale = ((i as f32 - 11.) / 19.).to_le_bytes();
            if precision == Precision::F32 {
                block.copy_from_slice(&scale);
            } else {
                block[..2].copy_from_slice(&scale[2..]);
                for (j, byte) in block[2..].iter_mut().enumerate() {
                    *byte = (17 * i + 53 * j) as u8;
                }
            }
        }
        let x: Vec<_> = (0..r.cols).map(|i| (i as f32 - 10.) / 13.).collect();
        let (copied, direct) = (Cell::new(0), Cell::new(0));
        let (shared, fail) = (Cell::new(0), Cell::new(false));
        let file = |tail| {
            copied.set(0);
            direct.set(0);
            File {
                header: header.encode().unwrap(),
                offset: r.offset,
                classifier: &data,
                tail,
                copied: &copied,
                direct: &direct,
                shared: &shared,
                fail: &fail,
                caller: std::thread::current().id(),
            }
        };
        for (first, count) in [(0, r.rows), (1, 4), (5, 2)] {
            let mut expected = Vec::new();
            for tail in [
                0,
                1,
                stride - 1,
                stride,
                stride + 1,
                stride * 4 - 1,
                data.len(),
            ] {
                let mut io = [0; 71];
                let mut reader = StreamWeights::open(file(tail), layout.size(), &mut io).unwrap();
                let mut y = vec![f32::NAN; count];
                reader.classifier_rows(&x, first, &mut y).unwrap();
                let bits: Vec<_> = y.iter().map(|v| v.to_bits()).collect();
                if tail == 0 {
                    expected = bits;
                } else {
                    assert_eq!(bits, expected);
                }
                let end = first + count;
                let resident = end.saturating_sub(r.rows - tail / stride).min(count);
                assert_eq!(direct.get(), resident * stride);
                assert_eq!(copied.get(), (count - resident) * stride);
            }
        }
        for batch in 2..=6 {
            let x: Vec<_> = (0..dim * batch).map(|i| (i as f32 - 31.) / 113.).collect();
            let mut expected = Vec::new();
            for tail in [0, 4 * stride + 1, data.len()] {
                let mut io = [0f32; 12];
                let mut reader = StreamWeights::open(
                    file(tail),
                    layout.size(),
                    bytemuck::cast_slice_mut(&mut io),
                )
                .unwrap();
                let mut y = vec![f32::NAN; r.rows * batch];
                reader
                    .project_many(Tensor::Classifier, &x, &mut y, batch)
                    .unwrap();
                let bits = bytemuck::cast_slice::<_, u32>(&y);
                if tail == 0 {
                    expected.extend_from_slice(bits);
                } else {
                    assert_eq!(bits, expected);
                }
                assert_eq!(direct.get() + copied.get(), data.len());
                if dim == 64 && batch == 5 {
                    assert_eq!(direct.get(), tail / stride * stride);
                }
                if r.rows == 43 && (4..=5).contains(&batch) {
                    let mut scratch = [0f32; 256];
                    let mut parallel = StreamWeights::open(
                        file(tail),
                        layout.size(),
                        bytemuck::cast_slice_mut(&mut scratch),
                    )
                    .unwrap();
                    if tail < data.len() {
                        fail.set(true);
                        assert_eq!(
                            parallel.project_many(Tensor::Classifier, &x, &mut y, batch),
                            Err(Error::ReadFailed)
                        );
                    }
                    shared.set(0);
                    copied.set(0);
                    direct.set(0);
                    y.fill(f32::NAN);
                    parallel
                        .project_many(Tensor::Classifier, &x, &mut y, batch)
                        .unwrap();
                    assert_eq!(shared.get() > 0, tail < data.len());
                    assert_eq!(direct.get(), tail / stride * stride);
                    assert_eq!(copied.get() + direct.get(), data.len());
                    assert_eq!(bytemuck::cast_slice::<_, u32>(&y), expected);
                }
            }
        }
    }
}

struct Source<'a> {
    raw: &'a [u8],
    max: usize,
    countdown: &'a Cell<Option<usize>>,
}
impl ReadAt for Source<'_> {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
        if let Some(n) = self.countdown.get() {
            self.countdown.set(n.checked_sub(1));
            if n == 0 {
                return Err(Error::ReadFailed);
            }
        }
        assert!(dst.len() <= self.max || (offset == 0 && dst.len() == 64));
        let offset = offset as usize;
        dst.copy_from_slice(
            self.raw
                .get(offset..offset + dst.len())
                .ok_or(Error::ReadFailed)?,
        );
        Ok(())
    }
}

#[test]
fn nonaligned_reads_match_mapped_decoder_and_io_failure_can_be_retried() {
    for precision in [Precision::F32, Precision::Bf16] {
        let c = Config {
            dim: 4,
            hidden: 6,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            vocab: 5,
            max_context: 8,
        };
        let h = Header {
            config: c,
            precision,
            tied: false,
            qkv_bias: false,
            split_rope: false,
            theta: 10000.,
            epsilon: 1e-5,
        };
        let layout = Layout::new(h).unwrap();
        let mut raw = h.encode().unwrap().to_vec();
        raw.resize(layout.size() as usize, 0);
        let mut v0 = vec![4u32, 6, 1, 2, 1, (-5i32) as u32, 8];
        let mut order = vec![Tensor::Embedding];
        order.extend(layer_tensors(0));
        // llama2.c puts down before up.
        order.swap(8, 9);
        order.extend([Tensor::FinalNorm, Tensor::Classifier]);
        for (j, t) in order.into_iter().enumerate() {
            if t == Tensor::Classifier {
                v0.extend([0; 16]);
            }
            let r = layout.region(t).unwrap();
            for i in 0..r.rows * r.cols {
                let v = (((i * 13 + j * 7) % 19) as f32 - 8.) / 16.;
                v0.push(v.to_bits());
                if precision == Precision::F32 {
                    let k = r.offset as usize + i * 4;
                    raw[k..k + 4].copy_from_slice(&v.to_le_bytes());
                } else {
                    let k = r.offset as usize + i * 2;
                    raw[k..k + 2].copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
        }
        let count = Cell::new(None);
        let source = Source {
            raw: &raw,
            max: 13,
            countdown: &count,
        };
        let mut buffer = [0; 13];
        let mut w = StreamWeights::open(source, raw.len() as u64, &mut buffer).unwrap();
        {
            use nomi::llm::Weights;
            let t = Tensor::FfnNorm(0);
            let x = [0., -0., 1., -4., 0.125, -3., 0.1, 0.9, 1., -1., 3., 1.];
            let mut expected = [f32::NAN; 12];
            for (row, dst) in x.chunks_exact(4).zip(expected.chunks_exact_mut(4)) {
                w.rms(t, row, dst).unwrap();
            }
            let mut actual = [f32::NAN; 12];
            count.set(Some(0));
            assert_eq!(w.rms_many(t, &x, &mut actual), Err(Error::ReadFailed));
            // A 13-byte reader takes two chunks for FP32 or one for BF16.
            count.set(Some(if precision == Precision::F32 { 2 } else { 1 }));
            w.rms_many(t, &x, &mut actual).unwrap();
            assert_eq!(count.get(), Some(0));
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            for (n, m) in [(0, 0), (5, 5), (12, 8), (8, 12)] {
                assert_eq!(
                    w.rms_many(t, &x[..n], &mut actual[..m]),
                    Err(Error::InvalidShape)
                );
            }
            assert_eq!(count.replace(None), Some(0));
        }
        let model = Llama::load_v0(bytemuck::cast_slice(&v0)).unwrap();
        let mut arena = vec![f32::NAN; c.arena_elements(4).unwrap()];
        let mut other = arena.clone();
        let mut a = Decoder::new(w, 4, &mut arena).unwrap();
        let mut b = model.session(4, &mut other).unwrap();
        assert_eq!(a.step(1).unwrap(), b.step(1).unwrap());
        count.set(Some(45));
        assert_eq!(a.prefill(&[3, 2]), Err(Error::ReadFailed));
        assert_eq!(a.position(), 1);
        assert_eq!(a.prefill(&[3, 2]).unwrap(), b.prefill(&[3, 2]).unwrap());
        assert_eq!(a.step(0).unwrap(), b.step(0).unwrap());
        for tile in [2, 3, 4] {
            a.reset();
            b.reset();
            let mut tmp = vec![f32::NAN; c.batch_elements(tile).unwrap()];
            assert!(a.prefill_batched(&[4, 2, 1], tile, &mut []).is_err());
            assert_eq!(a.position(), 0);
            count.set(Some(7));
            assert_eq!(
                a.prefill_batched(&[4, 2, 1], tile, &mut tmp),
                Err(Error::ReadFailed)
            );
            assert_eq!(a.position(), 0);
            assert_eq!(
                a.prefill_batched(&[4, 2, 1], tile, &mut tmp).unwrap(),
                b.prefill(&[4, 2, 1]).unwrap()
            );
            assert_eq!(a.step(3).unwrap(), b.step(3).unwrap());
        }
        b.reset();
        // Fail each individual read in turn, including reads of the second
        // classifier after the first guess has matched. None may commit KV.
        let greedy = |scores: &[f32]| {
            (1..scores.len()).fold(0, |best, j| if scores[j] > scores[best] { j } else { best })
                as u32
        };
        let mut correct = vec![2];
        for i in 0..3 {
            correct.push(greedy(b.step(correct[i]).unwrap()));
        }
        let mut work = vec![0.; c.batch_elements(3).unwrap()];
        for failed_read in 0.. {
            a.reset();
            count.set(Some(failed_read));
            let result = a.verify_greedy(&correct[..3], &mut work);
            count.set(None);
            if let Ok(result) = result {
                assert_eq!((result.consumed, result.next), (3, correct[3]));
                break;
            }
            assert_eq!(result, Err(Error::ReadFailed));
            assert_eq!(a.position(), 0);
            let retried = a.verify_greedy(&correct[..3], &mut work).unwrap();
            assert_eq!((retried.consumed, retried.next), (3, correct[3]));
            assert_eq!(a.position(), 3);
        }
    }
}

#[test]
fn signed_quantized_blocks_keep_row_tails_and_bf16_scale() {
    use nomi::llm::Weights;
    for dtype in [Precision::W4, Precision::W8] {
        let c = Config {
            dim: 34,
            hidden: 36,
            layers: 1,
            heads: 1,
            kv_heads: 1,
            vocab: 3,
            max_context: 2,
        };
        let h = Header {
            config: c,
            precision: dtype,
            tied: true,
            qkv_bias: false,
            split_rope: true,
            theta: 10000.,
            epsilon: 1e-5,
        };
        let lay = Layout::new(h).unwrap();
        let r = lay.region(Tensor::Embedding).unwrap();
        let mut raw = h.encode().unwrap().to_vec();
        raw.resize(lay.size() as usize, 0);
        let unit = dtype.block().1;
        for row in 0..r.rows {
            for block in 0..2 {
                let off = r.offset as usize + (row * 2 + block) * unit;
                raw[off..off + 2].copy_from_slice(&0x3f00u16.to_le_bytes()); // scale=0.5
                for j in 0..32 {
                    let q = (((row + j + block) % 15) as i8 - 7) as u8;
                    if dtype == Precision::W4 {
                        raw[off + 2 + j / 2] |= (q & 15) << ((j % 2) * 4);
                    } else {
                        raw[off + 2 + j] = q;
                    }
                }
            }
        }
        let count = Cell::new(None);
        let source = Source {
            raw: &raw,
            max: 37,
            countdown: &count,
        };
        let mut buffer = [0; 37];
        let mut w = StreamWeights::open(source, raw.len() as u64, &mut buffer).unwrap();
        let x = [1.; 34];
        let mut out = [0.; 3];
        w.project(Tensor::Classifier, &x, &mut out).unwrap();
        let input = (0..34 * 9)
            .map(|i| ((i * 11 % 13) as f32 - 5.) / 7.)
            .collect::<Vec<_>>();
        let mut mapped = StreamWeights::mapped_scheduled(&raw, common::TwoThreads).unwrap();
        for a in input.chunks_exact(34) {
            let mut serial = [0.; 3];
            w.project(Tensor::Classifier, a, &mut serial).unwrap();
            let mut parallel = [0.; 3];
            mapped
                .project(Tensor::Classifier, a, &mut parallel)
                .unwrap();
            assert_eq!(parallel.map(f32::to_bits), serial.map(f32::to_bits));
            mapped.classifier_rows(a, 1, &mut parallel[..2]).unwrap();
            assert_eq!(parallel[..2], serial[1..]);
        }
        for batch in [2, 3, 4, 5, 8, 9] {
            let mut tiled = vec![0.; 3 * batch];
            w.project_many(Tensor::Classifier, &input[..34 * batch], &mut tiled, batch)
                .unwrap();
            for (a, b) in input.chunks_exact(34).zip(tiled.chunks_exact(3)) {
                let mut single = [0.; 3];
                w.project(Tensor::Classifier, a, &mut single).unwrap();
                assert_eq!(
                    single.map(f32::to_bits),
                    <[f32; 3]>::try_from(b).unwrap().map(f32::to_bits)
                );
            }
        }
        for (i, &v) in out.iter().enumerate() {
            let mut decoded = [0.; 34];
            w.embedding(i, &mut decoded).unwrap();
            for (j, &a) in decoded.iter().enumerate() {
                assert_eq!(a, (((i + j % 32 + j / 32) % 15) as f32 - 7.) * 0.5);
            }
            assert_eq!(v, decoded.iter().sum::<f32>());
        }
    }
}

#[test]
fn quantized_projection_rounds_each_block_before_scaling_and_adding_it() {
    use nomi::llm::Weights;

    for precision in [Precision::W4, Precision::W8] {
        let unit = precision.block().1;
        for cols in (1..=32).chain(64..=96) {
            let h = Header {
                config: Config {
                    dim: 6,
                    hidden: cols,
                    layers: 1,
                    heads: 1,
                    kv_heads: 1,
                    vocab: 3,
                    max_context: 9,
                },
                precision,
                tied: true,
                qkv_bias: false,
                split_rope: false,
                theta: 10000.,
                epsilon: 1e-5,
            };
            let t = Tensor::Down(0);
            let layout = Layout::new(h).unwrap();
            let r = layout.region(t).unwrap();
            let mut data = h.encode().unwrap().to_vec();
            data.resize(layout.size() as usize, 0);
            let blocks = cols.div_ceil(32);
            let scale = |k: usize| [1.03125f32, 0.0234375, 3.25, 0.625, 0.][k % 5];
            let weight = |k: usize, i: usize| {
                let code = (k * 53 + i * 113) as u8;
                if precision == Precision::W4 {
                    (code % 16) as i8 - 8
                } else {
                    code as i8
                }
            };
            for k in 0..r.rows * blocks {
                let off = r.offset as usize + k * unit;
                data[off..off + 2].copy_from_slice(&scale(k).to_le_bytes()[2..]);
                for i in 0..32 {
                    let code = weight(k, i) as u8;
                    if precision == Precision::W4 {
                        data[off + 2 + i / 2] |= (code & 15) << (i % 2 * 4);
                    } else {
                        data[off + 2 + i] = code;
                    }
                }
            }
            let mut mapped = StreamWeights::mapped(&data).unwrap();
            // The read buffer crosses row boundaries and may split a row across tiles.
            let mut io = vec![0; 2 * unit + 1];
            let mut streamed = StreamWeights::open(&data[..], layout.size(), &mut io).unwrap();
            for batch in 1..=9 {
                let x: Vec<_> = (0..batch * cols)
                    .map(|i| ((37 * i % 127) as f32 - 63.) / (i % 17 + 1) as f32)
                    .collect();
                let mut expected = Vec::new();
                for token in x.chunks_exact(cols) {
                    for row in 0..r.rows {
                        let mut sum = 0.;
                        for (b, values) in token.chunks(32).enumerate() {
                            let k = row * blocks + b;
                            let mut dot = 0.;
                            for (i, &v) in values.iter().enumerate() {
                                dot += v * f32::from(weight(k, i));
                            }
                            sum += dot * scale(k);
                        }
                        expected.push(sum.to_bits());
                    }
                }
                for model in [&mut mapped, &mut streamed] {
                    let mut y = vec![f32::NAN; batch * r.rows];
                    model.project_many(t, &x, &mut y, batch).unwrap();
                    assert_eq!(
                        y.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn qkv_bias_is_layer_local_and_added_once_per_batch_position() {
    use nomi::llm::Weights;
    let h = Header {
        config: Config {
            dim: 4,
            hidden: 8,
            layers: 2,
            heads: 2,
            kv_heads: 1,
            vocab: 8,
            max_context: 4,
        },
        precision: Precision::W4,
        tied: true,
        qkv_bias: true,
        split_rope: true,
        theta: 1e6,
        epsilon: 1e-6,
    };
    let layout = Layout::new(h).unwrap();
    let mut raw = h.encode().unwrap().to_vec();
    raw.resize(layout.size() as usize, 0);
    for l in 0..2 {
        for (i, t) in [Tensor::Query(l), Tensor::Key(l), Tensor::Value(l)]
            .into_iter()
            .enumerate()
        {
            let b = layout.bias_region(t).unwrap().unwrap();
            for j in 0..b.cols {
                let pos = b.offset as usize + j * 4;
                raw[pos..pos + 4].copy_from_slice(&((l * 10 + i * 2 + j + 1) as f32).to_le_bytes());
            }
        }
    }
    let mut io = [0u8; 19];
    let mut model = StreamWeights::open(raw.as_slice(), raw.len() as u64, &mut io).unwrap();
    for l in 0..2 {
        for (i, t) in [Tensor::Query(l), Tensor::Key(l), Tensor::Value(l)]
            .into_iter()
            .enumerate()
        {
            let cols = layout.bias_region(t).unwrap().unwrap().cols;
            let mut y = vec![f32::NAN; 3 * cols];
            model.project_many(t, &[1.; 12], &mut y, 3).unwrap();
            for (j, v) in y.into_iter().enumerate() {
                assert_eq!(v, (l * 10 + i * 2 + j % cols + 1) as f32);
            }
        }
    }
}

#[test]
fn decode_and_prompt_traffic_match_each_packing_and_embedding_layout() {
    struct Count<'a>(&'a [u8], &'a Cell<u64>);
    impl ReadAt for Count<'_> {
        fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), Error> {
            self.1.set(self.1.get() + out.len() as u64);
            self.0.read_at(offset, out)
        }
    }
    let config = Config {
        dim: 6,
        hidden: 14,
        layers: 2,
        heads: 3,
        kv_heads: 1,
        vocab: 11,
        max_context: 2,
    };
    for precision in [
        Precision::Bf16,
        Precision::F32,
        Precision::W8,
        Precision::W4,
    ] {
        for tied in [true, false] {
            for qkv_bias in [true, false] {
                let h = Header {
                    config,
                    precision,
                    tied,
                    qkv_bias,
                    split_rope: true,
                    theta: 10000.,
                    epsilon: 0.00001,
                };
                let layout = Layout::new(h).unwrap();
                let mut raw = h.encode().unwrap().to_vec();
                raw.resize(layout.size() as usize, 0);
                let traffic = Cell::new(0);
                let mut scratch = [0u8; 128];
                let weights =
                    StreamWeights::open(Count(&raw, &traffic), layout.size(), &mut scratch)
                        .unwrap();
                let mut arena = vec![0.; config.arena_elements(2).unwrap()];
                let mut decoder = Decoder::new(weights, 2, &mut arena).unwrap();
                for token in [0, 10] {
                    let start = traffic.get();
                    decoder.step(token).unwrap();
                    assert_eq!(traffic.get() - start, layout.decode_read_bytes().unwrap());
                }
                decoder.reset();
                let start = traffic.get();
                let mut batch = vec![0.; config.batch_elements(2).unwrap()];
                decoder.prefill_batched(&[0, 10], 2, &mut batch).unwrap();
                // A second prompt token in this tile adds only its embedding.
                let (lanes, bytes) = precision.block();
                let extra = config.dim.div_ceil(lanes) * bytes;
                assert_eq!(
                    traffic.get() - start,
                    layout.decode_read_bytes().unwrap() + extra as u64
                );
            }
        }
    }
}

#[test]
fn streamed_bf16_row_tiles_preserve_partial_logits_and_batched_projections() {
    use nomi::{conv::PlaneExecutor, llm::Weights};

    struct ParallelFile<'a>(&'a [u8]);
    impl ReadAt for ParallelFile<'_> {
        fn overlap_reads(&self) -> bool {
            true
        }
        fn read_while(
            &mut self,
            off: u64,
            dst: &mut [u8],
            consume: &mut (dyn FnMut() + Send),
        ) -> Result<(), Error> {
            std::thread::scope(|scope| {
                scope.spawn(consume);
                self.read_at(off, dst)
            })
        }
        fn projection_executor(&self) -> Option<&dyn PlaneExecutor> {
            Some(&common::TwoThreads)
        }
        fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
            self.0.read_at(offset, dst)
        }
    }

    let h = Header {
        config: Config {
            dim: 6,
            hidden: 9,
            layers: 1,
            heads: 3,
            kv_heads: 1,
            vocab: 7,
            max_context: 8,
        },
        precision: Precision::Bf16,
        tied: true,
        qkv_bias: true,
        split_rope: false,
        theta: 10000.,
        epsilon: 1e-5,
    };
    let layout = Layout::new(h).unwrap();
    let mut data = h.encode().unwrap().to_vec();
    data.resize(layout.size() as usize, 0);
    for tensor in [Tensor::Down(0), Tensor::Query(0), Tensor::Classifier] {
        let r = layout.region(tensor).unwrap();
        for i in 0..r.rows * r.cols {
            let off = r.offset as usize + 2 * i;
            let value = ((i * 13 % 23) as f32 - 11.) / 7.;
            data[off..off + 2].copy_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        if let Some(bias) = layout.bias_region(tensor).unwrap() {
            for i in 0..bias.cols {
                let off = bias.offset as usize + 4 * i;
                data[off..off + 4].copy_from_slice(&(i as f32 + 0.25).to_le_bytes());
            }
        }
    }
    let mut scratch = [0u8; 31];
    let mut serial = StreamWeights::open(data.as_slice(), data.len() as u64, &mut scratch).unwrap();
    // Cover unaligned packed decode, partial rows, and four-row prompt tiles with tails.
    for (start, end) in [(1, 65), (0, 12), (0, 72), (0, 128), (0, 256)] {
        let mut words = [0.0f32; 64];
        let raw = &mut bytemuck::cast_slice_mut(&mut words)[start..end];
        let mut parallel =
            StreamWeights::open(ParallelFile(&data), data.len() as u64, raw).unwrap();
        for tensor in [Tensor::Down(0), Tensor::Query(0), Tensor::Classifier] {
            let r = layout.region(tensor).unwrap();
            for batch in [1, 2, 5] {
                let input: Vec<_> = (0..r.cols * batch)
                    .map(|i| ((17 * i % 31) as f32 - 15.) / 9.)
                    .collect();
                let mut expected = vec![f32::NAN; r.rows * batch];
                let mut actual = expected.clone();
                serial
                    .project_many(tensor, &input, &mut expected, batch)
                    .unwrap();
                parallel
                    .project_many(tensor, &input, &mut actual, batch)
                    .unwrap();
                assert_eq!(actual, expected);
                if batch == 1 && tensor == Tensor::Classifier {
                    parallel
                        .classifier_rows(&input, 2, &mut actual[..3])
                        .unwrap();
                    assert_eq!(actual[..3], expected[2..5]);
                }
            }
        }
    }

    // A 24-row pointwise tile followed by a short tail. Down has odd
    // reduction length, Query adds per-row bias, and Classifier is tied.
    let h = Header {
        config: Config {
            dim: 30,
            hidden: 33,
            vocab: 29,
            max_context: 32,
            ..h.config
        },
        ..h
    };
    let layout = Layout::new(h).unwrap();
    let mut data = h.encode().unwrap().to_vec();
    data.resize(layout.size() as usize, 0);
    for t in [Tensor::Query(0), Tensor::Down(0), Tensor::Classifier] {
        let r = layout.region(t).unwrap();
        for i in 0..r.cols * r.rows {
            let at = r.offset as usize + 2 * i;
            let w = ((i * 7 % 31) as f32 - 15.) / 17.;
            data[at..at + 2].copy_from_slice(&w.to_le_bytes()[2..]);
        }
        if let Some(bias) = layout.bias_region(t).unwrap() {
            for i in 0..bias.cols {
                let at = bias.offset as usize + 4 * i;
                data[at..at + 4].copy_from_slice(&(i as f32 - 1.25).to_le_bytes());
            }
        }
        for batch in [15, 16, 17, 84] {
            let words = (r.cols + r.cols.div_ceil(2) + batch) * 24;
            let x: Vec<_> = (0..batch * r.cols)
                .map(|i| ((i * 43 % 37) as f32 - 18.) / 13.)
                .collect();
            let mut serial =
                StreamWeights::open(data.as_slice(), data.len() as u64, &mut scratch).unwrap();
            let mut expected = vec![f32::NAN; r.rows * batch];
            serial.project_many(t, &x, &mut expected, batch).unwrap();
            for len in [words - 1, words] {
                let mut tile = vec![f32::NAN; len];
                let mut parallel = StreamWeights::open(
                    ParallelFile(&data),
                    data.len() as u64,
                    bytemuck::cast_slice_mut(&mut tile),
                )
                .unwrap();
                let mut y = vec![f32::NAN; r.rows * batch];
                parallel.project_many(t, &x, &mut y, batch).unwrap();
                assert_eq!(
                    bytemuck::cast_slice::<_, u32>(&y),
                    bytemuck::cast_slice::<_, u32>(&expected)
                );
            }
        }
    }
}

#[test]
fn overlapping_weight_reads_keep_block_order_and_join_on_failure() {
    use nomi::llm::Weights;
    use std::thread;

    struct Reader<'a> {
        data: &'a [u8],
        caller: thread::ThreadId,
        pairs: &'a Cell<usize>,
        fail_next: &'a Cell<bool>,
    }
    impl ReadAt for Reader<'_> {
        fn overlap_reads(&self) -> bool {
            true
        }

        fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
            assert_eq!(thread::current().id(), self.caller);
            self.data.read_at(offset, dst)
        }

        fn read_while(
            &mut self,
            offset: u64,
            dst: &mut [u8],
            consume: &mut (dyn FnMut() + Send),
        ) -> Result<(), Error> {
            self.pairs.set(self.pairs.get() + 1);
            thread::scope(|scope| {
                scope.spawn(consume);
                if self.fail_next.replace(false) {
                    dst.fill(0xff);
                    return Err(Error::ReadFailed);
                }
                self.read_at(offset, dst)
            })
        }
    }

    for precision in [
        Precision::F32,
        Precision::Bf16,
        Precision::W4,
        Precision::W8,
    ] {
        let header = Header {
            config: Config {
                dim: 34,
                hidden: 36,
                layers: 1,
                heads: 1,
                kv_heads: 1,
                vocab: 7,
                max_context: 8,
            },
            precision,
            tied: true,
            qkv_bias: false,
            split_rope: false,
            theta: 10000.,
            epsilon: 1e-5,
        };
        let layout = Layout::new(header).unwrap();
        let mut data = header.encode().unwrap().to_vec();
        data.resize(layout.size() as usize, 0);
        let r = layout.region(Tensor::Classifier).unwrap();
        let (lanes, unit) = precision.block();
        let len = r.rows * r.cols.div_ceil(lanes) * unit;
        for (i, block) in data[r.offset as usize..][..len]
            .chunks_exact_mut(unit)
            .enumerate()
        {
            let value = ((7 * i % 17) as f32 - 8.) / 8.;
            if precision == Precision::F32 {
                block.copy_from_slice(&value.to_le_bytes());
            } else {
                block[..2].copy_from_slice(&value.to_le_bytes()[2..]);
                for (j, b) in block[2..].iter_mut().enumerate() {
                    *b = (197 * i + 13 * j) as u8;
                }
            }
        }

        let mut mapped = StreamWeights::mapped(&data).unwrap();
        let input: Vec<_> = (0..r.cols * 5).map(|i| (i as f32 - 44.) / 9.).collect();
        for bytes in [unit, 2 * unit - 1, 159, len, len + 3] {
            let pairs = Cell::new(0);
            let fail_next = Cell::new(false);
            let reader = Reader {
                data: &data,
                caller: thread::current().id(),
                pairs: &pairs,
                fail_next: &fail_next,
            };
            let mut scratch = vec![0x5a; bytes + 2];
            let mut weights =
                StreamWeights::open(reader, layout.size(), &mut scratch[1..=bytes]).unwrap();
            for n in [1, 5] {
                let mut expected = vec![0.; n * r.rows];
                let mut result = vec![f32::NAN; n * r.rows];
                let x = &input[..r.cols * n];
                mapped
                    .project_many(Tensor::Classifier, x, &mut expected, n)
                    .unwrap();
                if bytes == 159 {
                    fail_next.set(true);
                    assert_eq!(
                        weights.project_many(Tensor::Classifier, x, &mut result, n),
                        Err(Error::ReadFailed)
                    );
                }
                weights
                    .project_many(Tensor::Classifier, x, &mut result, n)
                    .unwrap();
                assert!(
                    result
                        .iter()
                        .zip(expected)
                        .all(|(&v, w)| v.to_bits() == w.to_bits())
                );
            }
            assert_eq!(pairs.get() > 0, bytes == 159);
            assert_eq!((scratch[0], scratch[bytes + 1]), (0x5a, 0x5a));
        }
    }
}

#[test]
fn overlap_bf16_uses_complete_rows_before_the_resident_tail() {
    use nomi::{conv::PlaneExecutor, llm::Weights};
    struct File<'a> {
        data: &'a [u8],
        suffix: usize,
        pairs: &'a Cell<usize>,
        fail: &'a Cell<bool>,
    }
    impl ReadAt for File<'_> {
        fn projection_executor(&self) -> Option<&dyn PlaneExecutor> {
            Some(&common::TwoThreads)
        }
        fn resident_tail(&self) -> Option<(&[u8], &dyn PlaneExecutor)> {
            Some((&self.data[self.suffix..], &common::TwoThreads))
        }
        fn overlap_reads(&self) -> bool {
            true
        }
        fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
            assert!(offset < self.suffix as u64);
            self.data.read_at(offset, dst)
        }
        fn read_while(
            &mut self,
            offset: u64,
            dst: &mut [u8],
            consume: &mut (dyn FnMut() + Send),
        ) -> Result<(), Error> {
            self.pairs.set(self.pairs.get() + 1);
            std::thread::scope(|scope| {
                scope.spawn(consume);
                if self.fail.replace(false) {
                    return Err(Error::ReadFailed);
                }
                self.read_at(offset, dst)
            })
        }
    }

    let h = Header {
        config: Config {
            dim: 32,
            hidden: 64,
            vocab: 19,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            max_context: 8,
        },
        precision: Precision::Bf16,
        tied: false,
        qkv_bias: false,
        split_rope: false,
        theta: 10000.,
        epsilon: 1e-5,
    };
    let layout = Layout::new(h).unwrap();
    let mut data = h.encode().unwrap().to_vec();
    data.resize(layout.size() as usize, 0);
    let r = layout.region(Tensor::Classifier).unwrap();
    for (i, w) in data[r.offset as usize..].chunks_exact_mut(2).enumerate() {
        let v = ((i * 13 % 53) as f32 - 27.) / 7.;
        w.copy_from_slice(&v.to_le_bytes()[2..]);
    }
    let x: Vec<_> = (0..r.cols).map(|i| (i as f32 - 11.) / 9.).collect();
    let mut mapped = StreamWeights::mapped(&data).unwrap();
    let mut expected = vec![0.; r.rows];
    mapped
        .project(Tensor::Classifier, &x, &mut expected)
        .unwrap();
    let row = 2 * r.cols;
    for prefix in [
        0,
        row * 4,
        row * 5 + 1,
        row * 10,
        data.len() - r.offset as usize,
    ] {
        let pairs = Cell::new(0);
        let fail = Cell::new(prefix > row * 5);
        let reader = File {
            data: &data,
            suffix: r.offset as usize + prefix,
            pairs: &pairs,
            fail: &fail,
        };
        let mut buf = vec![0u8; 1 + 5 * row + 15];
        let mut weights = StreamWeights::open(reader, layout.size(), &mut buf[1..]).unwrap();
        let mut out = vec![0.; r.rows];
        if fail.get() {
            assert_eq!(
                weights.project(Tensor::Classifier, &x, &mut out),
                Err(Error::ReadFailed)
            );
        }
        weights.project(Tensor::Classifier, &x, &mut out).unwrap();
        assert!(
            out.iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(pairs.get() > 0, prefix > row * 5);
    }
}
