//! Make a small, self-contained input for verify_profile run --packed.
//! Every result has its own guarded region. Returning the whole arena also
//! catches writes to input pixels, alignment gaps and neighbouring operators.
use anyhow::{Context, Result, ensure};
use nomi::{
    graph::Span,
    qgraph::{Lookup, MAGIC, Op, attention::Attention, wide::WideOp},
};
use std::{env, fs, path::PathBuf};

#[derive(Default)]
struct Cases {
    arena: Vec<u8>,
    bank: Vec<u8>,
    ops: Vec<u8>,
}

fn span(start: usize, len: usize) -> Span {
    Span {
        start: start as u32,
        len: len as u32,
    }
}

impl Cases {
    fn region(&mut self, len: usize, skew: usize) -> Span {
        let start = self.arena.len() + 16 + skew;
        let end = (start + len + 16).next_multiple_of(16);
        self.arena.extend((self.arena.len()..end).map(|i| {
            // Nonuniform guards and distinct neighbours, including -128 and 127.
            let bits = (i as u32).wrapping_mul(0x9e37_79b9);
            ((bits >> 24) ^ (bits >> 11)) as u8
        }));
        span(start, len)
    }

    fn data(&mut self, s: Span) -> &mut [u8] {
        &mut self.arena[s.start as usize..][..s.len as usize]
    }

    fn constant(&mut self, bytes: &[u8]) -> Span {
        self.bank.resize(self.bank.len().next_multiple_of(16), 0);
        let s = span(self.bank.len(), bytes.len());
        self.bank.extend_from_slice(bytes);
        s
    }

    fn push(&mut self, op: Op) {
        self.ops.extend(postcard::to_allocvec(&op).unwrap());
    }

    fn interleaves(&mut self) {
        for (stride, start, pairs, skew) in [
            (16, 0, 16, 0),
            (64, 29, 32, 0),
            (128, 58, 64, 0),
            (240, 116, 120, 0),
            (240, 0, 232, 0),
            (32, 8, 24, 0),
            (48, 13, 24, 0),
            (24, 12, 12, 0),
            (64, 0, 32, 1),
        ] {
            let rows = 17;
            let left = self.region(rows * stride, skew);
            let right = self.region(rows * stride, 0);
            let dst = self.region(rows * pairs * 2, 0);
            self.push(Op::Wide(WideOp::Interleave {
                left,
                right,
                dst,
                stride: stride as u32,
                start,
                pairs: pairs as u32,
            }));
        }
    }

    fn dense_vectors(&mut self, even: bool) {
        // Exercise both sides of the dispatch threshold, an odd number
        // of filter groups and S3 bias records with optional energy limits.
        for (ic, oc, extended, skew) in [
            (128, 128, false, 0),
            (1024, 64, false, 0),
            (1536, 80, !even, 0),
            (784, 80, !even, 0),
            (1536, 64, false, 1),
        ] {
            let src = self.region(ic, skew);
            let dst = self.region(oc, 0);
            let certified = extended && ic == 784;
            let weights = self.constant(
                &(0..ic * oc)
                    .map(|i| {
                        let w = ((i * 37) ^ (i / 31)) as i8;
                        if certified { (w >> 3) as u8 } else { w as u8 }
                    })
                    .collect::<Vec<_>>(),
            );
            let mut records = Vec::new();
            for i in 0..oc {
                records.extend_from_slice(&(i as i32 * 983 - 27013).to_le_bytes());
                if extended && i % 16 == 15 {
                    records.extend_from_slice(&0u32.to_le_bytes());
                }
            }
            if certified {
                // 15 tiles * 16 inputs * 16 max weight * 128 fit 20 bits.
                // 49 input tiles include a short final interval.
                records.extend_from_slice(&15u32.to_le_bytes());
            }
            let bias = self.constant(&records);
            let shifts = self.constant(&(0..oc).map(|i| (10 + i % 8) as u8).collect::<Vec<_>>());
            self.push(Op::Conv {
                src,
                dst,
                weights,
                bias,
                shifts,
                hwc: [1, 1, ic as u32],
                kernel: [1; 2],
                stride: [1; 2],
                pad: [0; 2],
                groups: 1,
                lut: None,
            });
        }
    }

    fn layer_norm(&mut self) {
        use nomi::qgraph::transformer::TransformerOp;
        for wide in [false, true] {
            let bytes = 1 + usize::from(wide);
            for (n, skew) in [(3, 1), (64, 0), (128, 0), (256, 0), (504, 0), (512, 0)] {
                let pitch = n * bytes;
                // Exercise both prepared and direct affine transforms.
                let rows = if matches!(n, 128 | 256) { 9 } else { 4 };
                let src = self.region(pitch * rows, skew);
                // Extreme squares, constant rows, both signs and exact
                // half-unit ties in the bias. Test the 40-bit limit too.
                for (j, v) in self.data(src)[..2 * pitch]
                    .chunks_exact_mut(bytes)
                    .enumerate()
                {
                    let value = if j < n || j % 2 == 0 {
                        i16::MIN
                    } else {
                        i16::MAX
                    };
                    v.copy_from_slice(&value.to_le_bytes()[2 - bytes..]);
                }
                let gains: Vec<u8> = (0..pitch).map(|j| (j * 131 + 127) as u8).collect();
                let biases: Vec<u8> = (0..pitch).map(|j| (j * 27 + 1) as u8).collect();
                let gain = self.constant(&gains);
                let bias = self.constant(&biases);
                for (epsilon, gain_scale) in [(1e-5, 2.), (0., 1.), (1., 0.5)] {
                    let dst = self.region(pitch * rows, skew);
                    self.push(Op::Transformer(TransformerOp::LayerNorm {
                        src,
                        dst,
                        gain,
                        bias,
                        wide,
                        input_scale: 0.125,
                        gain_scale,
                        bias_scale: 0.5,
                        epsilon,
                    }));
                }
            }
        }
    }

    fn bilinear(&mut self) {
        use nomi::qgraph::tensor::TensorOp;
        for (h, w, c, oh, ow, skew) in [
            (3, 5, 16, 6, 10, 0),
            (4, 7, 96, 8, 14, 0),
            (4, 6, 32, 7, 11, 0),
            (9, 7, 24, 18, 14, 0),
            (3, 5, 16, 6, 10, 1),
            (2, 2, 32, 1, 1, 0),
            (9, 11, 2, 36, 44, 0),
            (5, 1, 3, 40, 8, 1),
            (4, 7, 1, 8, 14, 0),
            (4, 6, 4, 28, 42, 0),
            (1, 1, 2, 32, 32, 0),
            (3, 5, 16, 24, 40, 0),
            (3, 5, 128, 24, 40, 0),
            (3, 5, 32, 24, 40, 1),
        ] {
            let src = self.region(h * w * c, skew);
            let dst = self.region(oh * ow * c, 0);
            self.push(Op::Tensor(TensorOp::Bilinear {
                src,
                dst,
                hwc: [h as u32, w as u32, c as u32],
                output: [oh as u32, ow as u32],
            }));
        }
    }

    fn matrices(&mut self) {
        // Two batches per shape. Cover partial panels, odd input and output
        // addresses, and the 400- and 100-wide attention heads.
        for (m, k, n) in [
            (5, 32, 32),
            (9, 400, 400),
            (11, 100, 100),
            (7, 24, 16),
            (3, 16, 35),
            (5, 17, 51),
            (9, 35, 32),
            (8, 128, 16),
            (2, 64, 19),
            (17, 512, 32),
            (16, 32, 16),
            (3, 17, 16),
            (7, 64, 16),
            (9, 40, 128),
            (3, 32, 17),
            (13, 64, 100),
        ] {
            for (shift, skew) in [(8, 0), (14, 0), (13, 1), (7, 3)] {
                let left = self.region(2 * m * k, skew);
                let right = self.region(2 * k * n, 0);
                let dst = self.region(2 * m * n, skew);
                if shift == 14 {
                    // 32 * (-128)^2 = 524288, one beyond positive S3 QACC.
                    self.data(left).fill(128);
                    self.data(right).fill(128);
                }
                self.push(Op::MatMul {
                    left,
                    right,
                    dst,
                    m: m as u32,
                    k: k as u32,
                    n: n as u32,
                    shift,
                    packed: true,
                });
            }
        }
    }

    fn projection_strips(&mut self, even: bool) {
        // Exercise a single interior pixel, changing input alignment,
        // non-contiguous output groups, and the final clipped row.
        let table = self.constant(
            &(0..256)
                .map(|i| (i as u8).rotate_left(3))
                .collect::<Vec<_>>(),
        );
        for (h, w, stride, input, channels) in [
            (8usize, 3usize, 1usize, 3usize, 16usize),
            (9, 8, 2, 3, 16),
            (9, 19, 1, 3, 32),
            (11, 37, 2, 3, 48),
            (8, 22, 2, 3, 24),
            // A single pixel and odd strip lengths for each unrolled size,
            // plus a three-tile control using the generic loop.
            (1, 1, 1, 32, 16),
            (5, 7, 1, 32, 32),
            (1, 1, 1, 64, 32),
            (3, 13, 1, 64, 48),
            (3, 5, 1, 48, 16),
            // Narrow heads, including full groups with a four-byte change
            // in alignment on every pixel before the live four-lane tail.
            (3, 5, 1, 16, 1),
            (7, 9, 1, 96, 2),
            (1, 1, 1, 32, 4),
            (13, 18, 1, 96, 20),
            (3, 9, 1, 48, 36),
            (7, 3, 1, 16, 24),
            // Unpadded classifiers with several full groups and a tail.
            (1, 1, 1, 16, 34),
            (1, 13, 1, 16, 58),
            (5, 3, 1, 80, 42),
        ] {
            let k = if input == 3 { 3 } else { 1 };
            let taps = k * k * input;
            let pitch = taps.next_multiple_of(16);
            let src = self.region(h * w * input, 0);
            let pixels = h.div_ceil(stride) * w.div_ceil(stride);
            let packed_tail = channels >= 32 && channels % 4 == 2;
            let stored = if packed_tail {
                channels
            } else {
                channels.next_multiple_of(16)
            };
            let filters = (0..pitch * stored)
                .map(|i| {
                    if i / 16 % pitch < taps {
                        (((i * 13 + i / 16) % 7) as u8).wrapping_sub(3)
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>();
            let weights = self.constant(&filters);
            let bias = self.constant(
                &(0..channels as i32)
                    .flat_map(|i| (i * 11 - 71).to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let shifts = self.constant(
                &(0..channels)
                    .map(|i| 5 + ((if even { i + i / 16 } else { i / 16 }) % 4) as u8)
                    .collect::<Vec<_>>(),
            );
            for lut in [None, Some(Lookup::RELU), Some(table)] {
                let dst = self.region(pixels * channels, 0);
                macro_rules! conv {
                    ($op:ident) => {
                        Op::$op {
                            src,
                            dst,
                            weights,
                            bias,
                            shifts,
                            hwc: [h as u32, w as u32, input as u32],
                            kernel: [k as u32; 2],
                            stride: [stride as u32; 2],
                            pad: [(k / 2) as u32; 2],
                            groups: 1,
                            lut,
                        }
                    };
                }
                self.push(if input == 3 || (channels % 16 != 0 && !packed_tail) {
                    conv!(AlignedConv)
                } else {
                    conv!(Conv)
                });
            }
        }
    }

    fn odd_rows(&mut self) {
        // Exercise all word-bank columns, compact lookup, linear and ReLU.
        let table: Vec<_> = (0..1024)
            .map(|i| ((i / 4) as u8).rotate_left(i % 4) ^ (i % 4 * 27) as u8)
            .collect();
        let bank = self.constant(&table);
        let legacy = self.constant(&(0..256).map(|i| table[(i ^ 128) * 4]).collect::<Vec<_>>());
        let bias = self.constant(
            &(0..32i32)
                .flat_map(|i| (17 - 2 * i).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let shifts = self.constant(&[6; 32]);
        for (k, c) in [(1, 17), (1, 51), (3, 17), (3, 51), (3, 65), (7, 3)] {
            let src = self.region(8 * 19 * c, 0);
            let taps = k * k * c;
            let pitch = taps.next_multiple_of(16);
            let filters = self.constant(
                &(0..pitch * 32)
                    .map(|i| {
                        if i / 16 % pitch < taps {
                            (((i * 3 + i / 16 * 11) % 5) as u8).wrapping_sub(2)
                        } else {
                            0
                        }
                    })
                    .collect::<Vec<_>>(),
            );
            for (i, channels) in [17usize, 19, 16, 19, 17, 19, 17].into_iter().enumerate() {
                let lut = match i {
                    0..=3 => Some(span(bank.start as usize + i, 1021)),
                    4 => None,
                    5 => Some(Lookup::RELU),
                    _ => Some(legacy),
                };
                let dst = self.region(8 * 19 * channels, 0);
                self.push(Op::AlignedConv {
                    src,
                    dst,
                    weights: span(
                        filters.start as usize,
                        pitch * channels.next_multiple_of(16),
                    ),
                    bias: span(bias.start as usize, 4 * channels),
                    shifts: span(shifts.start as usize, channels),
                    hwc: [8, 19, c as u32],
                    kernel: [k as u32; 2],
                    stride: [1; 2],
                    pad: [(k / 2) as u32; 2],
                    groups: 1,
                    lut,
                });
            }
        }
    }

    fn compact_rows(&mut self) {
        // No extra weight vector after the last tap. Include the one-tap
        // remainder (gather only), both patch buffer sizes and clipped rows.
        let bias = self.constant(
            &(0..16i32)
                .flat_map(|i| (31 - 3 * i).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        for (k, c, stride, w) in [
            (1usize, 17usize, 1usize, 19usize),
            (1, 19, 1, 23),
            (3, 17, 2, 27),
            (3, 51, 1, 19),
            (7, 3, 2, 45),
            (7, 3, 2, 46),
        ] {
            let h = 17usize;
            let src = self.region(h * w * c, 0);
            let taps = k * k * c;
            let mut filters: Vec<_> = (0..taps * 16)
                .map(|i| (((i * 3 + i / 16 * 7) % 9) as u8).wrapping_sub(4))
                .collect();
            if k == 7 {
                // This lane is safe over the narrower input range, but
                // both signs exceed the S3 accumulator with full-range data.
                for row in filters.chunks_exact_mut(16) {
                    row[3] = 32;
                    row[7] = (-32i8) as u8;
                }
                if w == 45 {
                    for value in self.data(src) {
                        *value = (*value as i8 / 2) as u8;
                    }
                } else {
                    self.data(src).fill(128);
                }
            }
            let weights = self.constant(&filters);
            let shifts = self.constant(&[if k == 7 { 12 } else { 6 }; 16]);
            for lut in [None, Some(Lookup::RELU)] {
                let dst = self.region(h.div_ceil(stride) * w.div_ceil(stride) * 16, 0);
                self.push(Op::Conv {
                    src,
                    dst,
                    weights,
                    bias,
                    shifts,
                    hwc: [h as u32, w as u32, c as u32],
                    kernel: [k as u32; 2],
                    stride: [stride as u32; 2],
                    pad: [(k / 2) as u32; 2],
                    groups: 1,
                    lut,
                });
            }
        }
    }

    fn softmax(&mut self) {
        // A constant table gives exact half ties. The negative entries in the
        // last table and a negative scale exercise the scalar fallback.
        for kind in 0..4 {
            let mut table = Vec::new();
            for j in 0..256 {
                let value = match (kind, j) {
                    (0, _) | (_, 0) => 1.,
                    (1, _) => (-(j as f32) / 4.).exp(),
                    (2, _) => ((j * 3) % 113) as f32 / 112.,
                    _ if j % 2 == 1 => -0.01,
                    _ => 0.75,
                };
                table.extend(value.to_le_bytes());
            }
            let exp_table = self.constant(&table);
            for width in [16, 32, 33, 64, 100, 128, 256, 400] {
                let w = width as f32;
                let scales = [0.5 * w, 1.5 * w, 126.5 * w, 2048., 1_073_741_824., -1.];
                for (i, inv_output_scale) in scales.into_iter().enumerate() {
                    let src = self.region(7 * width, usize::from(i == 3));
                    let dst = self.region(7 * width, i);
                    for (y, row) in self.data(src).chunks_exact_mut(width).enumerate() {
                        row.fill(128);
                        row[(i * 3 + y * 5 + kind) % width] = [128, 129, 255, 0, 1, 126, 127][y];
                    }
                    self.push(Op::Softmax {
                        src,
                        dst,
                        width: width as u32,
                        exp_table,
                        inv_output_scale,
                    });
                }
            }
        }
    }

    fn joined(&mut self) {
        let weights = self.constant(&vec![192; 384 * 16]);
        let bias = self.constant(&[0; 64]);
        let shifts = self.constant(&[12; 16]);
        for (channels, upsample) in [
            ([128, 128, 128, 0], 0),
            ([128, 256, 0, 0], 1),
            ([256, 128, 0, 0], 2),
        ] {
            for dense in [false, true] {
                let mut sources = [span(0, 0); 4];
                for (i, &c) in channels.iter().enumerate().take_while(|(_, n)| **n != 0) {
                    let pixels = if upsample & (1 << i) == 0 { 96 } else { 24 };
                    let s = self.region(pixels * c as usize, 0);
                    sources[i] = s;
                    for (p, x) in self.data(s).chunks_exact_mut(c as usize).enumerate() {
                        // Same extrema. Only the sparse rows admit the energy proof.
                        x.fill(if dense { 128 } else { 0 });
                        x[p % 16] = 128;
                    }
                }
                let dst = self.region(96 * 16, 0);
                self.push(Op::JoinedPointwise {
                    sources,
                    channels,
                    upsample,
                    spatial: [8, 12],
                    dst,
                    weights,
                    bias,
                    shifts,
                    lut: None,
                });
            }
        }
    }

    fn windows(&mut self, even: bool) {
        // 16 filters, 3x3x128 taps of weight -16, no bias, shift 11.
        // Every row fits S3 QACC. A full bright window needs wider sums.
        let weights = self.constant(&vec![240; 9 * 128 * 16]);
        let mut words = vec![0; 64];
        if !even {
            let limit = (524287u64 - 1024).pow(2) / (9 * 128 * 16 * 16);
            words.extend((limit as u32).to_le_bytes());
        }
        let bias = self.constant(&words);
        let shifts = self.constant(&[11; 16]);
        for stride in [1usize, 2] {
            for w in [13, 16, 19, 22] {
                let src = self.region(8 * w * 128, 0);
                let dst = self.region(8 / stride * w.div_ceil(stride) * 16, 0);
                for (i, pixel) in self.data(src).chunks_exact_mut(128).enumerate() {
                    pixel.fill(if (3..7).contains(&(i % w)) { 36 } else { 4 });
                }
                self.push(Op::Conv {
                    src,
                    dst,
                    weights,
                    bias,
                    shifts,
                    hwc: [8, w as u32, 128],
                    kernel: [3; 2],
                    stride: [stride as u32; 2],
                    pad: [1; 2],
                    groups: 1,
                    lut: None,
                });
            }
        }
    }

    fn averages(&mut self) {
        // Every possible four-byte sum, including negative ties, appears
        // in a complete vector. Fill the other windows with guard data.
        for (h, w, c, skew) in [
            (2, 128, 16, 0),
            (9, 7, 48, 0),
            (6, 11, 16, 1),
            (9, 6, 17, 0),
        ] {
            for (kh, factor) in [(2, 0.25), (3, 1. / 3.)] {
                if h < kh {
                    continue;
                }
                let src = self.region(h * w * c, skew);
                if h == 2 {
                    let x = self.data(src);
                    for i in 0..=1020 {
                        for j in 0..4 {
                            let pixel = (j / 2) * w + 2 * (i / c) + j % 2;
                            x[pixel * c + i % c] = ((i + j) / 4).wrapping_sub(128) as u8;
                        }
                    }
                }
                let hwc = [h as u32, w as u32, c as u32];
                let kernel = [kh as u32, 2];
                let n = (h / kh) * (w / 2) * c;
                let dst = self.region(n, skew);
                self.push(Op::AveragePool {
                    src,
                    dst,
                    hwc,
                    kernel,
                    stride: kernel,
                    factor,
                });
                if kh == 3 {
                    let src = self.region(h * w * c * 2, skew);
                    let dst = self.region(n * 2, skew);
                    self.push(Op::Wide(WideOp::Average {
                        src,
                        dst,
                        hwc,
                        kernel,
                        stride: kernel,
                        factor,
                    }));
                }
            }
        }
    }

    fn temporal_depthwise(&mut self, even: bool) {
        for taps in 2usize..=7 {
            for (case, (frames, columns, channels)) in
                [(1usize, 1, 16usize), (37, 3, 48), (17, 1, 32), (5, 2, 32)]
                    .into_iter()
                    .enumerate()
            {
                // A horizontal 1D kernel and interleaved vertical time lanes.
                // Include one pixel, split work, unaligned input and a block
                // without uniform shifts or S3 accumulator headroom.
                let (h, w, kh, kw) = if columns == 1 {
                    (1, frames + taps - 1, 1, taps)
                } else {
                    (frames + taps - 1, columns, taps, 1)
                };
                let src = self.region(h * w * channels, usize::from(case == 2));
                let dst = self.region(frames * columns * channels, 0);
                let weights = self.constant(
                    &(0..channels * taps)
                        .map(|i| (i * 51 + i / 13) as u8)
                        .collect::<Vec<_>>(),
                );
                let bias = self.constant(
                    &(0..channels as i32)
                        .flat_map(|i| {
                            let v = if case == 3 && i == 0 {
                                490_000
                            } else {
                                i * 371 - 8277
                            };
                            v.to_le_bytes()
                        })
                        .collect::<Vec<_>>(),
                );
                let shifts = self.constant(
                    &(0..channels)
                        .map(|i| 6 + (if even || case == 3 { i } else { i / 16 } % 5) as u8)
                        .collect::<Vec<_>>(),
                );
                self.push(Op::Conv {
                    src,
                    dst,
                    weights,
                    bias,
                    shifts,
                    hwc: [h as u32, w as u32, channels as u32],
                    kernel: [kh as u32, kw as u32],
                    stride: [1, 1],
                    pad: [0, 0],
                    groups: channels as u32,
                    lut: (taps % 2 == case % 2).then_some(Lookup::RELU),
                });
            }
        }
    }

    fn depthwise(&mut self, even: bool) {
        let bank = self.constant(
            &(0..=255u8)
                .flat_map(|v| [v ^ 0x55, v.wrapping_mul(7), v.reverse_bits(), !v])
                .collect::<Vec<_>>(),
        );
        // The same 3x3 weights are clipped on up to four sides. Cover one
        // window, short vertical runs, uneven core splits and many blocks.
        for (h, w, c, sy, sx, py, px) in [
            (3usize, 3usize, 16usize, 1, 1, 0, 0),
            (5, 11, 16, 1, 1, 1, 1),
            (3, 3, 32, 1, 1, 1, 1),
            (5, 3, 48, 2, 1, 1, 0),
            (4, 9, 64, 1, 2, 0, 1),
            (7, 7, 240, 1, 1, 1, 1),
            (14, 14, 128, 2, 2, 1, 1),
            (13, 15, 80, 2, 2, 1, 1),
            (9, 10, 32, 1, 1, 0, 0),
            (6, 17, 48, 1, 1, 1, 0),
            (3, 10, 32, 3, 4, 1, 1),
            (7, 7, 40, 1, 1, 1, 1),
            (5, 7, 32, 1, 1, 2, 2),
            (2, 2, 32, 1, 1, 1, 1),
        ] {
            let oh = (h + 2 * py - 3) / sy + 1;
            let ow = (w + 2 * px - 3) / sx + 1;
            let weights = self.constant(
                &(0..c * 9)
                    .map(|i| ((i * 13 + i / 7) % 37) as u8)
                    .map(|v| v.wrapping_sub(18))
                    .collect::<Vec<_>>(),
            );
            let bias = self.constant(
                &(0..c as i32)
                    .flat_map(|i| (101 - 3 * i).to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let shifts = self.constant(
                &(0..c)
                    .map(|i| 6 + (if even { i } else { i / 16 } % 4) as u8)
                    .collect::<Vec<_>>(),
            );
            let src = self.region(h * w * c, 0);
            // Exercise in-place activation after all channel blocks, both
            // on a singleton and across a core split with clipped edges.
            let tables = (0..4)
                .filter(|_| c == 16 || (h, w, c) == (5, 3, 48))
                .map(|i| Some(span(bank.start as usize + i, 1021)));
            for lut in [None, Some(Lookup::RELU)].into_iter().chain(tables) {
                let dst = self.region(oh * ow * c, 0);
                self.push(Op::Conv {
                    src,
                    dst,
                    weights,
                    bias,
                    shifts,
                    hwc: [h as u32, w as u32, c as u32],
                    kernel: [3; 2],
                    stride: [sy as u32, sx as u32],
                    pad: [py as u32, px as u32],
                    groups: c as u32,
                    lut,
                });
            }
        }
        // Make just the last block ineligible. Earlier blocks must still
        // match the generic path when a whole-layer kernel declines the job.
        for case in 0..6 {
            let src = self.region(7 * 7 * 64, usize::from(case == 0));
            let dst = self.region(7 * 7 * 64, usize::from(case == 1));
            let weights = self.constant(&[128; 9 * 64]);
            let mut words = [0i32; 64];
            if case == 2 {
                words[63] = 524287;
            }
            let bias = self.constant(bytemuck::cast_slice(&words));
            let mut exponents = [8u8; 64];
            exponents[63] = match case {
                3 => 255, // -1, a left shift
                4 => 31,
                _ => 8,
            };
            let shifts = self.constant(&exponents);
            let lut = (case == 5).then(|| self.constant(&(0..=255).rev().collect::<Vec<_>>()));
            self.push(Op::Conv {
                src,
                dst,
                weights,
                bias,
                shifts,
                hwc: [7, 7, 64],
                kernel: [3; 2],
                stride: [1; 2],
                pad: [1; 2],
                groups: 64,
                lut,
            });
        }
    }

    fn depthwise16(&mut self, even: bool) {
        // Full and clipped three-column strips, one-pixel runs, independent
        // horizontal and vertical strides, and unaligned fallback.
        for (h, w, c, sy, sx, pad, skew) in [
            (3usize, 3usize, 8usize, 1, 1, 0, 0),
            (3, 9, 24, 1, 1, 1, 0),
            (5, 3, 48, 2, 1, 1, 0),
            (7, 17, 16, 2, 2, 1, 0),
            (8, 10, 16, 1, 3, 1, 0),
            (6, 11, 32, 1, 1, 2, 0),
            (3, 8, 16, 1, 1, 1, 1),
        ] {
            let oh = (h + 2 * pad - 3) / sy + 1;
            let ow = (w + 2 * pad - 3) / sx + 1;
            let src = self.region(h * w * c * 2, skew);
            let filter = self.constant(
                &(0..c * 9)
                    .flat_map(|i| ((i * 7349 + 19) as i16).to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let bias = self.constant(
                &(0..c as i64)
                    .flat_map(|i| ((i - 5) << 29).to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let shifts = self.constant(
                &(0..c)
                    .map(|i| 15 + (if even { i } else { i / 8 } % 6) as u8)
                    .collect::<Vec<_>>(),
            );
            for relu in [false, true] {
                let dst = self.region(oh * ow * c * 2, skew);
                self.push(Op::Wide(WideOp::Conv {
                    src,
                    dst,
                    filter,
                    bias,
                    shifts,
                    hwc: [h as u32, w as u32, c as u32],
                    kernel: [3; 2],
                    stride: [sy as u32, sx as u32],
                    pad: [pad as u32; 2],
                    groups: c as u32,
                    relu,
                    weight8: false,
                    activation8: false,
                    dilation: 1,
                }));
            }
        }
    }

    fn projections(&mut self) {
        // Half and full vectors, overlapping windows, word-pitched outputs,
        // and single-position layers that split by channel instead of pixel.
        for (pixels, c, width, oc) in [
            (9, 4, 1, 8),
            (8, 8, 1, 10),
            (7, 12, 2, 16),
            (2, 16, 1, 8),
            (7, 24, 1, 18),
            (5, 32, 3, 16),
            (1, 192, 1, 16),
            (11, 192, 1, 12),
            (13, 384, 1, 8),
            (3, 512, 1, 16),
            // One input vector, grouped weights with and without a tail,
            // and the single saved row of a wide OCR classifier.
            (5, 8, 1, 24),
            (7, 8, 1, 26),
            (1, 80, 1, 42),
            (1, 80, 1, 64),
        ] {
            for weight8 in [true, false] {
                if !weight8 && c % 8 != 0 {
                    continue;
                }
                for (skew, relu) in [(0, false), (0, true), (8, false)] {
                    let w = pixels + width - 1;
                    let src = self.region(2 * w * c, skew);
                    let dst = self.region(2 * pixels * oc, 0);
                    let len = c * width * oc * if weight8 { 1 } else { 2 };
                    let bytes = (0..len).map(|i| (i * 61 + i / 7) as u8).collect::<Vec<_>>();
                    let filter = self.constant(&bytes);
                    // A model may place the INT64 biases at any byte offset.
                    // Keep the filter aligned to exercise the PIE backend.
                    let pad = usize::from(skew != 0);
                    let mut bytes = vec![0; pad];
                    bytes.extend((0..oc).flat_map(|i| ((i as i64 - 5) * 257).to_le_bytes()));
                    let slot = self.constant(&bytes);
                    let bias = span(slot.start as usize + pad, oc * 8);
                    // Distinct shifts per group catch stale shift registers.
                    let scales = (0..oc).map(|i| [0, 1, 8, 13, 16, 20, 29, 31][(i + i / 8) % 8]);
                    let shifts = self.constant(&scales.collect::<Vec<_>>());
                    let hwc = [1, w as u32, c as u32];
                    let kernel = [1, width as u32];
                    self.push(Op::Wide(if weight8 {
                        WideOp::PackedConvW8 {
                            src,
                            dst,
                            filter,
                            bias,
                            shifts,
                            hwc,
                            kernel,
                            relu,
                        }
                    } else {
                        WideOp::PackedConv {
                            src,
                            dst,
                            filter,
                            bias,
                            shifts,
                            hwc,
                            kernel,
                            relu,
                        }
                    }));
                }
            }
        }
    }

    fn attention(&mut self) {
        let exp = (0..2048)
            .map(|i| (-(i as f32) / 64.).exp())
            .collect::<Vec<_>>();
        let exp_table = self.constant(bytemuck::cast_slice(&exp));
        let scores = core::array::from_fn::<_, 512, _>(|i| 127usize.saturating_sub(i) as u8);
        let score_table = self.constant(&scores);
        // Every nonempty subset of the four 16-key groups. With unit
        // queries, low keys are beyond the last nonzero table entry.
        let masks = (1..16).map(|mask| (64, 0, mask));
        let tails = [(16, 0), (32, 4), (48, 7), (65, 9), (97, 12), (129, 21)];
        for (tokens, index_shift, mask) in masks.chain(tails.map(|(n, s)| (n, s, 0))) {
            let qkv = core::array::from_fn(|_| self.region(tokens * 64, 0));
            let dst = self.region(tokens * 64, 0);
            if mask != 0 {
                self.data(qkv[0]).fill(1);
                for (i, group) in self.data(qkv[1]).chunks_exact_mut(16 * 64).enumerate() {
                    group.fill(if mask & (1 << i) == 0 { 128 } else { 1 });
                }
            }
            self.push(Op::BlockedKeyValueAttention(Attention {
                qkv,
                dst,
                heads: 1,
                width: 64,
                wide: false,
                exp_table,
                score_table,
                index_shift,
                logit_scale: 1. / 4096.,
                value_scale: 1. / 64.,
                output_scale: 128.,
            }));
        }
        // Compare the contiguous and strided value kernels to the host.
        // The 44-row case is the tail of a 300-token decoder. At 141,
        // the last 13 rows exercise the scalar remainder after 12 SIMD rows.
        for tokens in [8, 12, 44, 64, 141] {
            for blocked in [false, true] {
                let qkv = core::array::from_fn(|_| self.region(tokens * 48, 0));
                let dst = self.region(tokens * 48, 0);
                if tokens == 64 {
                    // All scores equal one before conversion to Q29.
                    // Large totals of both signs must survive the shift.
                    self.data(qkv[0]).fill(0);
                    for (i, v) in self.data(qkv[2]).chunks_exact_mut(2).enumerate() {
                        let x = if i % 2 == 0 { i16::MIN } else { i16::MAX };
                        v.copy_from_slice(&x.to_le_bytes());
                    }
                }
                let op = Attention {
                    qkv,
                    dst,
                    heads: 1,
                    width: 24,
                    wide: true,
                    exp_table,
                    score_table,
                    index_shift: 18,
                    logit_scale: 1. / 536870912.,
                    value_scale: 1. / 8192.,
                    output_scale: 4096.,
                };
                self.push(if blocked {
                    Op::BlockedAttention(op)
                } else {
                    Op::Attention(op)
                });
            }
        }
    }

    fn pack(&self, even: bool) -> Vec<u8> {
        let size = self.arena.len();
        let mut out = MAGIC.to_vec();
        for word in [
            size,
            0,
            size,
            0,
            1,
            self.ops.len(),
            self.bank.len(),
            2 | usize::from(even),
            0,
            size,
            0,
        ] {
            out.extend((word as u32).to_le_bytes());
        }
        out.extend(&self.ops);
        out.resize(out.len().next_multiple_of(16), 0);
        out.extend(&self.bank);
        out
    }
}

fn cases(even: bool) -> Cases {
    let mut cases = Cases::default();
    cases.matrices();
    cases.odd_rows();
    cases.compact_rows();
    cases.softmax();
    cases.joined();
    cases.windows(even);
    cases.depthwise(even);
    cases.depthwise16(even);
    cases.averages();
    cases.temporal_depthwise(even);
    cases.projections();
    cases.projection_strips(even);
    if even {
        cases.attention();
    }
    cases.interleaves();
    cases.bilinear();
    cases.dense_vectors(even);
    cases.layer_norm();
    cases
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let chip = args.next().context("expected s3 or p4")?;
    let out = PathBuf::from(args.next().context("expected output directory")?);
    ensure!(matches!(chip.as_str(), "s3" | "p4") && args.next().is_none());
    let c = cases(chip == "p4");
    fs::create_dir(&out)?;
    fs::write(out.join("model.q8"), c.pack(chip == "p4"))?;
    fs::write(out.join("input.i8"), c.arena)?;
    Ok(())
}

#[test]
fn portable_run_preserves_all_guards_and_inputs() {
    for even in [false, true] {
        let c = cases(even);
        let pack = c.pack(even);
        let model = nomi::qgraph::Model::load(&pack).unwrap();
        let mut arena: Vec<_> = c.arena.iter().map(|&x| x as i8).collect();
        model.run(&mut arena).unwrap();
        let mut untouched = 0;
        for op in model.operations() {
            let dst = op.unwrap().destination();
            let start = dst.start as usize;
            assert!(start >= untouched + 16);
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&arena[untouched..start]),
                &c.arena[untouched..start]
            );
            untouched = start + dst.len as usize;
        }
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&arena[untouched..]),
            &c.arena[untouched..]
        );
    }
}
