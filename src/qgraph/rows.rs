//! Independent contiguous output bands of one validated operator.
use crate::Error;

/// Nearest-neighbour joins need pairs of output rows; ordinary convolutions need one.
/// Work per output is a scheduling estimate in scalar MAC equivalents.
#[derive(Clone, Copy)]
pub struct RowWork {
    pub row_bytes: usize,
    pub rows_per_group: usize,
    pub cost_per_output: usize,
}

impl RowWork {
    pub(super) fn new(row_bytes: usize, cost_per_output: usize) -> Self {
        Self {
            row_bytes,
            rows_per_group: 1,
            cost_per_output,
        }
    }

    /// Starting row and byte offset of the second half. Reject tiny jobs or
    /// bands with no complete row group on one side.
    pub fn midpoint(self, bytes: usize, minimum_cost: usize) -> Option<(usize, usize)> {
        let group = self.row_bytes.checked_mul(self.rows_per_group)?;
        if group == 0
            || !bytes.is_multiple_of(group)
            || bytes.saturating_mul(self.cost_per_output) < minimum_cost
        {
            return None;
        }
        let groups = bytes / group / 2;
        (groups != 0).then(|| (groups * self.rows_per_group, groups * group))
    }
}

/// A synchronous executor must finish every output band before returning.
/// Each job receives its first absolute work row and a disjoint mutable slice.
/// A work row can represent one pixel or one block of single-pixel filters.
pub trait RowExecutor<K> {
    fn run<F>(&self, kernel: &K, output: &mut [i8], work: RowWork, job: F) -> Result<(), Error>
    where
        F: Fn(&K, usize, &mut [i8]) -> Result<(), Error> + Sync;
}

/// Execute each operator on the calling thread.
pub struct Serial;

impl<K> RowExecutor<K> for Serial {
    #[inline(always)]
    fn run<F>(&self, kernel: &K, output: &mut [i8], _: RowWork, job: F) -> Result<(), Error>
    where
        F: Fn(&K, usize, &mut [i8]) -> Result<(), Error> + Sync,
    {
        job(kernel, 0, output)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{
        graph::Span,
        qgraph::{Op, Portable},
        quant::Rounding,
    };
    use std::{thread, vec, vec::Vec};

    struct Threads;
    impl<K: Sync> RowExecutor<K> for Threads {
        fn run<F>(&self, k: &K, out: &mut [i8], work: RowWork, job: F) -> Result<(), Error>
        where
            F: Fn(&K, usize, &mut [i8]) -> Result<(), Error> + Sync,
        {
            let (row, split) = work.midpoint(out.len(), 0).expect("two complete bands");
            let (head, tail) = out.split_at_mut(split);
            thread::scope(|s| {
                let remote = s.spawn(|| job(k, row, tail));
                job(k, 0, head).and(remote.join().unwrap())
            })
        }
    }

    #[test]
    fn single_pixel_filters_split_only_at_complete_packed_records() {
        for (channels, outputs, limits, spill) in [
            (32, 32, false, None),
            (17, 48, false, None),
            (1536, 80, true, None),
            (1536, 80, true, Some(1)),
        ] {
            let record = 16 + usize::from(limits);
            let bias_words = outputs / 16 * record + usize::from(spill.is_some());
            let weights = channels * outputs;
            let mut words = vec![0u32; bias_words + (weights + outputs).div_ceil(4)];
            for (i, value) in words[..bias_words].iter_mut().enumerate() {
                *value = if i % record == 16 {
                    u32::MAX
                } else {
                    (i as i32 * 983 - 27013) as u32
                };
            }
            if let Some(interval) = spill {
                words[bias_words - 1] = interval;
            }
            let data: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
            let start = bias_words * 4;
            for (j, v) in data[start..start + weights].iter_mut().enumerate() {
                *v = ((j * 37) ^ (j / 31)) as u8;
            }
            for (j, v) in data[start + weights..].iter_mut().enumerate() {
                *v = (9 + j % 8) as u8;
            }
            let op = Op::Conv {
                src: span(0, channels),
                dst: span(channels, outputs),
                weights: span(start, weights),
                bias: span(0, start),
                shifts: span(start + weights, outputs),
                hwc: [1, 1, channels as u32],
                kernel: [1; 2],
                stride: [1; 2],
                pad: [0; 2],
                groups: 1,
                lut: None,
            };
            for round in [Rounding::HalfEven, Rounding::HalfUp] {
                if limits && round == Rounding::HalfEven {
                    continue;
                }
                let mut input: Vec<_> = (0..channels + outputs + 16)
                    .map(|i| (i * 29) as i8)
                    .collect();
                let mut expected = input.clone();
                op.execute(data, round, &mut expected).unwrap();
                op.execute_with(data, round, &mut input, &Portable, &Threads)
                    .unwrap();
                assert_eq!(input, expected);
                if spill.is_some() {
                    for invalid in [0u32, channels as u32 / 16 + 1, u32::MAX] {
                        data[start - 4..start].copy_from_slice(&invalid.to_le_bytes());
                        assert_eq!(
                            op.execute(data, round, &mut input),
                            Err(Error::InvalidShape)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn packed_matrix_projects_each_worker_band_and_can_decline_an_individual_panel() {
        use crate::{
            qgraph::{Aligned, BlockKernel, ConvBlock},
            quant::Requant,
        };
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct Panels(AtomicUsize);
        impl BlockKernel for Panels {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn convolve(&self, block: &ConvBlock<'_>, out: &mut [i8]) -> bool {
                assert_eq!(block.filter_geometry(), [1, 1, 32]);
                assert_eq!(block.input.len(), out.len());
                assert_eq!(block.channels.bias, &[0; 16]);
                assert!(block.energy_limit.is_none() && block.channels.lut.is_none());
                if block.base == 16 {
                    return false;
                }
                let scale =
                    Requant::new(block.channels.shifts[0], block.channels.rounding).unwrap();
                block.visit_batched_strips(out, |s, dst| {
                    self.0.fetch_add(s.pixels, Ordering::Relaxed);
                    for (i, row) in dst.chunks_mut(s.output_pixel_stride).enumerate() {
                        let start = i * s.input_pixel_stride;
                        let x = &s.input[start..start + 32];
                        for (lane, value) in row[..16].iter_mut().enumerate() {
                            let sum = x
                                .iter()
                                .zip(s.weights.chunks_exact(16))
                                .map(|(&x, w)| i32::from(x) * i32::from(w[lane]))
                                .sum();
                            *value = scale.apply(sum);
                        }
                    }
                })
            }
        }
        // Two different batches, each split into two and three rows.
        let op = Op::MatMul {
            left: Span { start: 0, len: 320 },
            right: Span {
                start: 320,
                len: 2048,
            },
            dst: Span {
                start: 2368,
                len: 320,
            },
            m: 5,
            k: 32,
            n: 32,
            shift: 9,
            packed: true,
        };
        for round in [Rounding::HalfEven, Rounding::HalfUp] {
            let mut actual = Aligned(core::array::from_fn::<i8, 2704, _>(|i| {
                (((i * 73) ^ (i >> 6)) % 111) as i8 - 55
            }));
            let mut expected = actual;
            op.execute(&[], round, &mut expected.0).unwrap();
            let backend = Panels(AtomicUsize::new(0));
            op.execute_with(&[], round, &mut actual.0, &backend, &Threads)
                .unwrap();
            assert_eq!(backend.0.load(Ordering::Relaxed), 10);
            assert_eq!(actual.0, expected.0);
        }
    }

    #[test]
    fn narrow_strips_match_portable_including_the_last_eight_channels() {
        use crate::qgraph::{BlockKernel, ConvBlock, ConvStrip, StripRows};
        use core::sync::atomic::{AtomicUsize, Ordering};

        // Consume exactly the slices that the two PIE kernels receive.
        struct Partial(AtomicUsize, bool);
        impl BlockKernel for Partial {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn convolve_partial(&self, b: &ConvBlock<'_>, out: &mut [i8]) -> bool {
                let visit = |s: ConvStrip<'_>, dest: &mut [i8], grid: StripRows| {
                    let lanes = b.lanes();
                    let row_len = (s.pixels - 1) * s.output_pixel_stride + lanes;
                    assert_eq!(dest.len(), row_len + (grid.count - 1) * grid.output_stride);
                    if grid.count > 1 {
                        assert_eq!([s.columns, s.rows], [3, 3]);
                    }
                    assert_eq!(s.input.as_ptr() as usize % 8, 0);
                    assert_eq!(dest.as_ptr() as usize % 8, 0);
                    assert_eq!(s.weights.as_ptr() as usize % lanes, 0);
                    if lanes == 8 {
                        self.0.fetch_add(s.pixels * grid.count, Ordering::Relaxed);
                    }
                    for row in 0..grid.count {
                        let input = &s.input[row * grid.input_stride..];
                        let dest = &mut dest[row * grid.output_stride..][..row_len];
                        for (p, pixel) in dest.chunks_mut(s.output_pixel_stride).enumerate() {
                            for (lane, value) in pixel[..lanes].iter_mut().enumerate() {
                                let mut sum = b.channels.bias[lane];
                                for y in 0..s.rows {
                                    let start = p * s.input_pixel_stride + y * s.input_row_stride;
                                    let taps = if b.is_depthwise() {
                                        s.columns
                                    } else {
                                        s.input_channels
                                    };
                                    for t in 0..taps {
                                        let x = if b.is_depthwise() {
                                            t * s.input_channels + lane
                                        } else {
                                            t
                                        };
                                        let w = y * s.weight_row_stride + t * lanes + lane;
                                        sum +=
                                            i32::from(input[start + x]) * i32::from(s.weights[w]);
                                    }
                                }
                                *value = crate::quant::requantize(
                                    sum,
                                    b.channels.shifts[lane],
                                    b.channels.rounding,
                                );
                            }
                        }
                    }
                };
                if self.1 {
                    b.visit_partial_strip_rows(out, visit)
                } else {
                    b.visit_partial_strips(out, |s, dest, lanes| {
                        assert_eq!(lanes, b.lanes());
                        visit(
                            s,
                            dest,
                            StripRows {
                                count: 1,
                                input_stride: 0,
                                output_stride: 0,
                            },
                        );
                    })
                }
            }
        }
        for (ic, oc, k, stride, pad, active) in [
            (8, 8, 3, 1, 1, true),
            (24, 24, 3, 2, 0, true),
            (24, 24, 3, 1, 1, true),
            (24, 24, 3, 2, 2, true),
            (40, 40, 3, 2, 1, true),
            (24, 24, 1, 1, 0, true),
            (16, 24, 1, 1, 0, true),
            (32, 24, 1, 1, 0, true),
            (96, 20, 1, 1, 0, false),
            (24, 23, 1, 1, 0, false),
        ] {
            let (h, w) = (9, 11);
            let groups = if k == 1 { 1 } else { ic };
            let n = h * w * ic;
            let pixels = ((h + pad * 2 - k) / stride + 1) * ((w + pad * 2 - k) / stride + 1);
            let count = pixels * oc;
            let weights = k * k * ic / groups * oc;
            let op = Op::Conv {
                src: span(0, n),
                dst: span(n, count),
                weights: span(0, weights),
                bias: span(weights, 4 * oc),
                shifts: span(weights + 4 * oc, oc),
                hwc: [h as u32, w as u32, ic as u32],
                kernel: [k as u32; 2],
                stride: [stride as u32; 2],
                pad: [pad as u32; 2],
                groups: groups as u32,
                lut: None,
            };
            let mut data = vec![0u128; (weights + 5 * oc).div_ceil(16)];
            let data = bytemuck::cast_slice_mut::<_, u8>(&mut data);
            for (i, v) in data[..weights].iter_mut().enumerate() {
                *v = (i * 31) as u8;
            }
            data[weights + 4 * oc..].fill(9);
            let mut storage = vec![0u128; (n + count).div_ceil(16) + 1];
            let actual = bytemuck::cast_slice_mut::<_, i8>(&mut storage);
            for (i, v) in actual.iter_mut().enumerate() {
                *v = (i * 37) as i8;
            }
            let mut expected = actual.to_vec();
            op.execute(data, Rounding::HalfEven, &mut expected).unwrap();
            for combined in [false, true] {
                actual[n..n + count].fill(-77);
                let backend = Partial(AtomicUsize::new(0), combined);
                op.execute_with(data, Rounding::HalfEven, actual, &backend, &Threads)
                    .unwrap();
                assert_eq!(
                    backend.0.load(Ordering::Relaxed),
                    if active { pixels } else { 0 }
                );
                assert_eq!(actual, expected);
            }
        }
    }
    fn span(start: usize, len: usize) -> Span {
        Span {
            start: start as u32,
            len: len as u32,
        }
    }

    #[test]
    fn adjacent_interleaved_bands_respect_both_sources_and_offsets() {
        use crate::qgraph::wide::WideOp;
        for (stride, start, pairs) in [
            (24, 0, 12),
            (64, 29, 32),
            (128, 58, 64),
            (240, 116, 120),
            (16, 0, 16),
        ] {
            let rows = 9;
            let n = stride * rows;
            let size = 2 * pairs * rows;
            let mut arena: Vec<_> = (0..2 * n + size + 1)
                .map(|i| (i * 129 + i / 17) as i8)
                .collect();
            let expected = arena.clone();
            let op = |start: usize, pairs: usize, dst| {
                Op::Wide(WideOp::Interleave {
                    left: span(0, n),
                    right: span(n, n),
                    dst,
                    stride: stride as u32,
                    start: start as u32,
                    pairs: pairs as u32,
                })
            };
            let dst = span(2 * n, size);
            op(start, pairs, dst)
                .execute_with(&[], Rounding::HalfUp, &mut arena, &Portable, &Threads)
                .unwrap();
            assert_eq!(&arena[..2 * n], &expected[..2 * n]);
            assert_eq!(arena.last(), expected.last());
            for i in 0..rows {
                for j in 0..pairs {
                    let x = i * stride + start + j;
                    let y = 2 * n + 2 * (i * pairs + j);
                    assert_eq!(arena[y..y + 2], [expected[x], expected[n + x]]);
                }
            }
            for invalid in [
                op(start, 0, dst),
                op(stride - pairs + 1, pairs, dst),
                op(start, pairs, span(2 * n, size - 1)),
                op(start, pairs, span(n, size)),
            ] {
                assert!(
                    invalid
                        .execute_with(&[], Rounding::HalfEven, &mut arena, &Portable, &Serial)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn padded_windows_clip_rows_and_write_only_live_lanes_on_both_bands() {
        use crate::qgraph::{BlockKernel, ConvBlock};
        use core::sync::atomic::{AtomicUsize, Ordering};
        struct Windows(AtomicUsize);
        impl BlockKernel for Windows {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn padded_windows(&self, block: &ConvBlock<'_>, out: &mut [i8]) -> bool {
                block.visit_padded_windows(out, |s, dest| {
                    assert_eq!(s.input.as_ptr() as usize % 16, 0);
                    assert_eq!(s.weights.as_ptr() as usize % 16, 0);
                    let lanes = dest.len() - (s.pixels - 1) * s.output_pixel_stride;
                    assert!(matches!(lanes, 3 | 16));
                    self.0.fetch_add(s.pixels * lanes, Ordering::Relaxed);
                    for (p, pixel) in dest.chunks_mut(s.output_pixel_stride).enumerate() {
                        for (lane, value) in pixel[..lanes].iter_mut().enumerate() {
                            let mut sum = block.channels.bias[lane];
                            for y in 0..s.rows {
                                let from = p * s.input_pixel_stride + y * s.input_row_stride;
                                for t in 0..s.columns * s.input_channels {
                                    let w = y * s.weight_row_stride + t * 16 + lane;
                                    sum += i32::from(s.input[from + t]) * i32::from(s.weights[w]);
                                }
                            }
                            *value = crate::quant::requantize(
                                sum,
                                block.channels.shifts[lane],
                                block.channels.rounding,
                            );
                        }
                    }
                })
            }
        }

        // This 1152-byte window exceeds the gather scratch space. The last
        // thirteen lanes contain nonzero weights and must never be stored.
        const IC: usize = 128;
        const OC: usize = 19;
        const N: usize = 9 * 11 * IC;
        const TAPS: usize = 9 * IC;
        const W: usize = TAPS * 32;
        let mut params = vec![0u128; (W + 5 * OC).div_ceil(16)];
        let data = bytemuck::cast_slice_mut::<_, u8>(&mut params);
        for (i, w) in data[..W].iter_mut().enumerate() {
            *w = ((i * 13 + i / 37) % 17) as u8;
        }
        data[W + 4 * OC..].fill(9);
        for step in [1usize, 2] {
            let (oh, ow) = (9usize.div_ceil(step), 11usize.div_ceil(step));
            let op = Op::AlignedConv {
                src: span(0, N),
                dst: span(N, oh * ow * OC),
                weights: span(0, W),
                bias: span(W, 4 * OC),
                shifts: span(W + 4 * OC, OC),
                hwc: [9, 11, IC as u32],
                kernel: [3; 2],
                stride: [step as u32; 2],
                pad: [1; 2],
                groups: 1,
                lut: None,
            };
            let mut storage =
                vec![0x55555555555555555555555555555555u128; (N + oh * ow * OC).div_ceil(16) + 1];
            let actual = bytemuck::cast_slice_mut::<_, i8>(&mut storage);
            for (i, v) in actual[..N].iter_mut().enumerate() {
                *v = (i * 37 + i / 31) as i8;
            }
            let mut expected = actual.to_vec();
            for y in 0..oh {
                for x in 0..ow {
                    for c in 0..OC {
                        let mut sum = 0i32;
                        for k in 0..9 {
                            let iy = (y * step + k / 3).wrapping_sub(1);
                            let ix = (x * step + k % 3).wrapping_sub(1);
                            if iy < 9 && ix < 11 {
                                for ch in 0..IC {
                                    let w = (c / 16 * TAPS + k * IC + ch) * 16 + c % 16;
                                    sum += i32::from(actual[(iy * 11 + ix) * IC + ch])
                                        * i32::from(data[w]);
                                }
                            }
                        }
                        expected[N + (y * ow + x) * OC + c] =
                            crate::quant::requantize(sum, 9, Rounding::HalfEven);
                    }
                }
            }
            let mut portable = actual.to_vec();
            op.execute(data, Rounding::HalfEven, &mut portable).unwrap();
            assert_eq!(portable, expected);
            let backend = Windows(AtomicUsize::new(0));
            op.execute_with(data, Rounding::HalfEven, actual, &backend, &Threads)
                .unwrap();
            assert_eq!(backend.0.load(Ordering::Relaxed), oh * ow * OC);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn scale_blocks_check_every_shift_byte_and_ignore_inactive_lanes() {
        use crate::qgraph::scales;

        for rounding in [Rounding::HalfUp, Rounding::HalfEven] {
            for n in 1..=16 {
                for index in 0..n {
                    for shift in i8::MIN..=i8::MAX {
                        let mut shifts = [7; 16];
                        shifts[index] = shift;
                        shifts[n..].fill(i8::MIN);
                        let result = scales(&[0; 16][..n], &shifts, 9, rounding);
                        if !(-31..=31).contains(&shift) {
                            assert!(matches!(result, Err(Error::InvalidQuantization)));
                            continue;
                        }
                        let checked = result.unwrap();
                        let live = &shifts[..n];
                        assert_eq!(&checked.shifts.0[..n], live);
                        assert!(checked.shifts.0[n..].iter().all(|&s| s == live[0]));
                        assert_eq!(checked.right_only, live.iter().all(|&s| s >= 0));
                        let uniform = rounding == Rounding::HalfUp
                            && live[0] > 0
                            && live.iter().all(|&s| s == live[0]);
                        assert_eq!(
                            checked.uniform_half_up,
                            uniform.then_some((live[0] - 1) as u8)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scale_blocks_check_both_bias_bounds_for_each_lane() {
        use crate::qgraph::scales;

        let max_taps = i32::MAX as usize / 16384;
        for taps in [1, 9, 768, max_taps] {
            let room = i32::MAX - (taps * 16384) as i32;
            for lane in 0..16 {
                for bias in [i32::MIN, -room - 1, -room, room, room + 1, i32::MAX] {
                    let mut values = [0; 16];
                    values[lane] = bias;
                    let result = scales(&values, &[7; 16], taps, Rounding::HalfUp);
                    assert_eq!(result.is_ok(), (-room..=room).contains(&bias));
                }
            }
        }
        assert!(scales(&[i32::MIN; 16], &[7; 16], 0, Rounding::HalfEven).is_ok());
        assert!(scales(&[0; 16], &[7; 16], max_taps + 1, Rounding::HalfEven).is_err());
    }

    #[test]
    fn split_channel_scales_and_integer_average_match_exact_rounding() {
        let n = 8 * 6 * 16;
        let data: Vec<u8> = (0..16).map(|i| (i * 43) as u8).collect();
        for round in [Rounding::HalfEven, Rounding::HalfUp] {
            for op in [
                Op::Mul {
                    left: span(0, n),
                    right: span(n, 16),
                    dst: span(2 * n, n),
                    shift: 7,
                },
                Op::Mul {
                    left: span(0, n),
                    right: span(n, n),
                    dst: span(2 * n, n),
                    shift: 6,
                },
                Op::PRelu {
                    src: span(0, n),
                    dst: span(2 * n, n),
                    alpha: span(0, 16),
                    positive: -2,
                    negative: 5,
                },
                Op::AveragePool {
                    src: span(0, n),
                    dst: span(2 * n, n / 4),
                    hwc: [8, 6, 16],
                    kernel: [2, 2],
                    stride: [2, 2],
                    factor: 0.25,
                },
            ] {
                let mut actual: Vec<i8> = (0..3 * n).map(|i| (i * 71 + i / 47) as i8).collect();
                let mut expected = actual.clone();
                op.execute(&data, round, &mut expected).unwrap();
                op.execute_with(&data, round, &mut actual, &Portable, &Threads)
                    .unwrap();
                assert_eq!(actual, expected);
                if matches!(op, Op::AveragePool { .. }) {
                    for (i, &v) in actual[2 * n..2 * n + n / 4].iter().enumerate() {
                        let at = (i / 48) * 192 + (i / 16 % 3) * 32 + i % 16;
                        let sum: f32 = [0, 16, 96, 112]
                            .iter()
                            .map(|d| f32::from(actual[at + d]))
                            .sum();
                        assert_eq!(v, round.to_i8(sum * 0.25));
                    }
                }
            }
        }
    }

    #[test]
    fn constant_add_splits_at_broadcast_boundaries_and_saturates() {
        for width in [1, 2, 15, 16, 19, 32, 6906] {
            let n = width * 5;
            let bank: Vec<_> = (0..width).map(|i| (i * 71 + 97) as u8).collect();
            let mut arena: Vec<_> = (0..n * 2 + 1).map(|i| (i * 93 + 29) as i8).collect();
            let op = Op::AddConstant {
                src: span(0, n),
                dst: span(n, n),
                values: span(0, width),
            };
            let guard = arena[2 * n];
            op.execute_with(&bank, Rounding::HalfEven, &mut arena, &Portable, &Threads)
                .unwrap();
            for i in 0..n {
                assert_eq!(arena[n + i], arena[i].saturating_add(bank[i % width] as i8));
            }
            assert_eq!(arena[2 * n], guard);
        }
    }

    #[test]
    fn bias_updates_saturate_owned_rows_and_keep_partial_overlap_invalid() {
        use crate::qgraph::wide::{Binary, Operand, WideOp};
        for wide in [false, true] {
            for length in [1, 7, 16, 33, 6906] {
                let width = length * if wide { 2 } else { 1 };
                let n = width * 5;
                let bank: Vec<_> = (0..width).map(|i| (i * 71 + 97) as u8).collect();
                let arena: Vec<_> = (0..2 * n + 3).map(|i| (i * 93 + 29) as i8).collect();
                let op = |start| {
                    let src = span(1, n);
                    let dst = span(start, n);
                    let values = span(0, width);
                    if wide {
                        Op::Wide(WideOp::Binary {
                            left: src,
                            dst,
                            right: Operand::Constant(values),
                            kind: Binary::Add,
                            factor: 1.0,
                        })
                    } else {
                        Op::AddConstant { src, dst, values }
                    }
                };
                let mut actual = arena.clone();
                let mut reference = arena.clone();
                op(n + 1)
                    .execute_with(
                        &bank,
                        Rounding::HalfEven,
                        &mut reference,
                        &Portable,
                        &Threads,
                    )
                    .unwrap();
                op(1)
                    .execute_with(&bank, Rounding::HalfEven, &mut actual, &Portable, &Threads)
                    .unwrap();
                assert_eq!(actual[0], arena[0]);
                assert_eq!(actual[1..1 + n], reference[1 + n..1 + 2 * n]);
                assert_eq!(actual[1 + n..], arena[1 + n..]);
                assert!(
                    op(2)
                        .execute(&bank, Rounding::HalfEven, &mut actual)
                        .is_err()
                );
                assert!(
                    op(1)
                        .execute(&bank[..width - 1], Rounding::HalfEven, &mut actual)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn int16_windows_match_scalar_at_padded_edges_and_across_temporal_splits() {
        use crate::qgraph::{
            BlockKernel,
            wide::{Pointwise16, WideOp, shifted},
        };
        use core::sync::atomic::{AtomicUsize, Ordering};
        struct Rows(AtomicUsize);
        impl BlockKernel for Rows {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn pointwise16(&self, block: &Pointwise16<'_>, out: &mut [u8]) -> bool {
                let windows = block
                    .input
                    .windows(block.filter.len())
                    .step_by(block.input_stride);
                let cells = out.chunks_mut(block.output_stride);
                assert_eq!(windows.len(), cells.len());
                let word = |b: &[u8]| i64::from(i16::from_le_bytes([b[0], b[1]]));
                for (x, cell) in windows.zip(cells) {
                    let sum = x
                        .chunks_exact(2)
                        .zip(block.filter.chunks_exact(2))
                        .fold(block.bias, |sum, (a, b)| sum + word(a) * word(b));
                    let v = shifted(sum, block.shift, block.rounding);
                    cell[..2].copy_from_slice(&if block.relu { v.max(0) } else { v }.to_le_bytes());
                    self.0.fetch_add(1, Ordering::Relaxed);
                }
                true
            }
        }
        for (h, w, c, kh, kw, stride, pad) in [
            (9, 13, 3, 3, 3, 2, 1),
            (3, 2, 3, 3, 3, 1, 2),
            (1, 19, 16, 1, 5, 1, 0),
        ] {
            let oc = 7;
            let pixels = ((h + 2 * pad - kh) / stride + 1) * ((w + 2 * pad - kw) / stride + 1);
            let size = 2 * h * w * c;
            let bytes = 2 * pixels * oc;
            let weights = 2 * c * kh * kw * oc;
            let mut bank: Vec<u8> = (0..weights).map(|i| (i * 37 + i / 5) as u8).collect();
            for b in 0..oc {
                bank.extend_from_slice(&(b as i64 * 393728 - 600123).to_le_bytes());
            }
            bank.extend((0..oc).map(|i| 15 + i as u8));
            for rounding in [Rounding::HalfEven, Rounding::HalfUp] {
                let op = Op::Wide(WideOp::Conv {
                    src: span(0, size),
                    dst: span(size, bytes),
                    filter: span(0, weights),
                    bias: span(weights, 8 * oc),
                    shifts: span(weights + 8 * oc, oc),
                    hwc: [h as u32, w as u32, c as u32],
                    kernel: [kh as u32, kw as u32],
                    pad: [pad as u32; 2],
                    stride: [stride as u32; 2],
                    groups: 1,
                    relu: rounding == Rounding::HalfUp,
                    weight8: false,
                    activation8: false,
                    dilation: 1,
                });
                let mut actual: Vec<i8> = (0..size + bytes + 1)
                    .map(|i| (i * 77 + i / 3) as i8)
                    .collect();
                let mut expected = actual.clone();
                let backend = Rows(AtomicUsize::new(0));
                op.execute(&bank, rounding, &mut expected).unwrap();
                op.execute_with(&bank, rounding, &mut actual, &backend, &Threads)
                    .unwrap();
                assert_eq!(backend.0.load(Ordering::Relaxed), pixels * oc);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn packed_signed_filters_match_the_channel_major_layout_at_each_split() {
        use crate::qgraph::wide::WideOp;
        for (h, w, ic, kh, kw, oc, step, ww) in [
            (1usize, 1usize, 16, 1, 1, 24, 1, 2),
            (1, 9, 8, 1, 5, 16, 1, 2),
            (3, 5, 24, 1, 1, 8, 1, 2),
            (1, 1, 8, 3, 3, 8, 2, 2),
            (1, 1, 3, 3, 3, 8, 2, 2),
            (5, 13, 3, 3, 3, 24, 2, 2),
            (7, 8, 3, 3, 3, 16, 1, 2),
            (1, 6, 16, 3, 3, 16, 1, 2),
            (5, 1, 8, 3, 3, 16, 1, 2),
            (2, 2, 24, 3, 3, 8, 1, 2),
            (4, 2, 16, 3, 3, 8, 2, 2),
            (5, 7, 8, 3, 3, 24, 1, 2),
            (5, 7, 16, 3, 3, 16, 2, 2),
            (6, 8, 24, 3, 3, 24, 2, 2),
            (1, 1, 4, 1, 1, 16, 1, 1),
            (1, 9, 20, 1, 3, 24, 1, 1),
            (3, 5, 16, 1, 1, 8, 1, 1),
            (1, 7, 80, 1, 1, 26, 1, 2),
            (1, 1, 16, 1, 1, 14, 1, 2),
            (3, 5, 12, 1, 1, 20, 1, 1),
        ] {
            let pad = usize::from(kh == 3);
            let input = h * w * ic * 2;
            let oh = (h + 2 * pad - kh) / step + 1;
            let ow = (w + 2 * pad - kw) / step + 1;
            let output = oh * ow * oc * 2;
            let taps = kh * kw * ic;
            let filter = taps * oc * ww;
            let packed_taps = if ic == 3 { 32 } else { taps };
            let packed_filter = packed_taps * oc * ww;
            let shifts = filter + oc * 8;
            let mut dense = vec![0u8; shifts + oc];
            // A nonzero padding sentinel catches stale RGB patch samples.
            let mut packed = vec![0x55; packed_filter + 9 * oc];
            for ch in 0..oc {
                for tap in 0..taps {
                    let v =
                        (((tap * 47 + ch * 71 + tap * ch * 13) % 1531) as i16 - 765).to_le_bytes();
                    let i = ww * (ch * taps + tap);
                    let j = if ch < oc / 8 * 8 {
                        ww * ((ch / 8 * packed_taps + tap) * 8 + ch % 8)
                    } else {
                        i
                    };
                    dense[i..i + ww].copy_from_slice(&v[..ww]);
                    packed[j..j + ww].copy_from_slice(&v[..ww]);
                }
                let start = filter + ch * 8;
                dense[start..start + 8]
                    .copy_from_slice(&(123_456 - (ch as i64) * 12345).to_le_bytes());
                dense[shifts + ch] = 9 + (ch % 9) as u8;
            }
            packed[packed_filter..].copy_from_slice(&dense[filter..]);
            let mut a: Vec<i8> = (0..input + output + 8)
                .map(|i| (i * 93 + i / 23) as i8)
                .collect();
            let mut b = a.clone();
            let src = span(0, input);
            let dst = span(input, output);
            let bias = span(filter, 8 * oc);
            let shifts = span(shifts, oc);
            let hwc = [h as u32, w as u32, ic as u32];
            let kernel = [kh as u32, kw as u32];
            for relu in [false, true] {
                let normal = Op::Wide(WideOp::Conv {
                    src,
                    dst,
                    filter: span(0, filter),
                    bias,
                    shifts,
                    hwc,
                    kernel,
                    stride: [step as u32; 2],
                    pad: [pad as u32; 2],
                    groups: 1,
                    relu,
                    weight8: ww == 1,
                    activation8: false,
                    dilation: 1,
                });
                let filter = packed_filter;
                let bias = span(filter, 8 * oc);
                let shifts = span(filter + 8 * oc, oc);
                let fast = Op::Wide(if ww == 1 {
                    WideOp::PackedConvW8 {
                        src,
                        dst,
                        filter: span(0, filter),
                        bias,
                        shifts,
                        hwc,
                        kernel,
                        relu,
                    }
                } else if kh == 3 {
                    WideOp::PackedConv3x3 {
                        src,
                        dst,
                        filter: span(0, filter),
                        bias,
                        shifts,
                        hwc,
                        stride: step as u32,
                        relu,
                    }
                } else {
                    WideOp::PackedConv {
                        src,
                        dst,
                        filter: span(0, filter),
                        bias,
                        shifts,
                        hwc,
                        kernel,
                        relu,
                    }
                });
                normal.execute(&dense, Rounding::HalfEven, &mut a).unwrap();
                if (kh == 3 && oh == 1) || (oh * ow == 1 && !oc.is_multiple_of(8)) {
                    fast.execute(&packed, Rounding::HalfEven, &mut b).unwrap();
                } else {
                    fast.execute_with(&packed, Rounding::HalfEven, &mut b, &Portable, &Threads)
                        .unwrap();
                }
                assert_eq!(a, b);
                let mut broken = packed.clone();
                broken[filter..filter + 8].copy_from_slice(&i64::MAX.to_le_bytes());
                assert_eq!(
                    fast.execute(&broken, Rounding::HalfEven, &mut b),
                    Err(Error::InvalidQuantization)
                );
            }
        }
    }

    #[test]
    fn projection_extents_cover_exactly_the_last_strided_row() {
        use crate::qgraph::wide::Projection16;
        let mut p = Projection16 {
            input: &[0; 192],
            input_stride: 32,
            weights: &[0; 1024],
            weight8: false,
            rows: 3,
            row_bytes: 32,
            input_row_stride: 64,
            weight_row_stride: 384,
            biases: &[0; 64],
            shifts: &[0; 8],
            output_stride: 32,
            rounding: Rounding::HalfEven,
            relu: false,
        };
        assert_eq!(p.positions(48), Some(2));
        assert_eq!(p.positions(47), None);
        p.input = &p.input[..191];
        assert_eq!(p.positions(48), None);
        p.input = &[0; 192];
        p.weight_row_stride = 385;
        assert_eq!(p.positions(48), None);
        p.weight_row_stride = usize::MAX;
        assert_eq!(p.positions(48), None);
        p.weight_row_stride = 384;
        p.input_row_stride = usize::MAX;
        assert_eq!(p.positions(48), None);
        p.rows = 0;
        assert_eq!(p.positions(48), None);
    }

    #[test]
    fn broadcast_multiply_rounds_once_even_for_a_split_inside_the_channel_vector() {
        use crate::qgraph::wide::{Binary, Operand, WideOp};
        // Values from the 28th (zero-based) operation of PP-OCRv6-rec.
        // The product is just below a negative tie when scaled by 2^-11.
        let activations = [-1786i16, 1786, 1, -1, 3, -3, i16::MIN, i16::MAX];
        let channels = [22485i16, 22485, 1024, 1024, 1024, 1024, i16::MIN, i16::MIN];
        let expected = [-19609i16, 19609, 0, 0, 2, -2, i16::MAX, i16::MIN];
        let mut arena = [0i8; 112];
        for (i, value) in activations
            .iter()
            .cycle()
            .take(24)
            .chain(&channels)
            .enumerate()
        {
            arena[2 * i..][..2].copy_from_slice(bytemuck::cast_slice(&value.to_le_bytes()));
        }
        let op = Op::Wide(WideOp::Binary {
            left: span(0, 48),
            right: Operand::Tensor(span(48, 16)),
            dst: span(64, 48),
            kind: Binary::Mul,
            factor: 1.0 / 2048.0,
        });
        op.execute_with(&[], Rounding::HalfEven, &mut arena, &Portable, &Threads)
            .unwrap();
        for (actual, value) in arena[64..].chunks_exact(2).zip(expected.iter().cycle()) {
            assert_eq!(bytemuck::cast_slice::<i8, u8>(actual), value.to_le_bytes());
        }
    }

    #[test]
    fn scalar_word_product_preserves_the_fp32_rounding_step() {
        use crate::qgraph::wide::{Binary, Operand, WideOp};
        let n = 2 * 65536;
        let mut data = vec![0i8; 2 * n];
        for (x, bytes) in (i16::MIN..=i16::MAX).zip(data.chunks_exact_mut(2)) {
            bytes.copy_from_slice(bytemuck::cast_slice(&x.to_le_bytes()));
        }
        // Include a product just above 1024.5 that becomes a tie in FP32.
        for (y, bits) in [
            (16384i16, 15),
            (1, 15),
            (1, 16),
            (2, 32),
            (8194, 16),
            (-2, 3),
        ] {
            let factor = 1. / 2f32.powi(bits);
            let op = Op::Wide(WideOp::Binary {
                left: span(0, n),
                right: Operand::Constant(span(0, 2)),
                dst: span(n, n),
                kind: Binary::Mul,
                factor,
            });
            op.execute_with(
                &y.to_le_bytes(),
                Rounding::HalfEven,
                &mut data,
                &Portable,
                &Threads,
            )
            .unwrap();
            for (x, bytes) in (i16::MIN..=i16::MAX).zip(data[n..].chunks_exact(2)) {
                let scaled = (i32::from(x) * i32::from(y)) as f32 * factor;
                let expected = scaled.round_ties_even() as i16;
                assert_eq!(
                    bytemuck::cast_slice::<i8, u8>(bytes),
                    expected.to_le_bytes()
                );
            }
        }
    }

    #[test]
    fn vector_square_rounds_the_full_integer_product_once_for_all_i16_values() {
        use crate::qgraph::wide::{Binary, Operand, WideOp};
        let n = 2 * 65536;
        let op = Op::Wide(WideOp::Binary {
            left: span(0, n),
            right: Operand::Tensor(span(0, n)),
            dst: span(n, n),
            kind: Binary::Mul,
            factor: 1.0 / 65536.0,
        });
        let mut data = vec![0i8; 2 * n];
        for (x, bytes) in (i16::MIN..=i16::MAX).zip(data.chunks_exact_mut(2)) {
            bytes.copy_from_slice(bytemuck::cast_slice(&x.to_le_bytes()));
        }
        op.execute_with(&[], Rounding::HalfEven, &mut data, &Portable, &Threads)
            .unwrap();
        for (x, bytes) in (i16::MIN..=i16::MAX).zip(data[n..].chunks_exact(2)) {
            let exact = f64::from(x) * f64::from(x) / 65536.0;
            let expected = libm::rint(exact) as i16;
            let actual = i16::from_le_bytes([bytes[0] as u8, bytes[1] as u8]);
            assert_eq!(actual, expected, "sample {x}");
        }
    }

    #[test]
    fn pool_strips_exclude_border_taps_and_end_on_the_last_live_lane() {
        use crate::qgraph::BlockKernel;
        use core::sync::atomic::{AtomicUsize, Ordering};
        struct Strips(AtomicUsize);
        impl BlockKernel for Strips {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn max_pool_strip(
                &self,
                input: &[i8],
                out: &mut [i8],
                pitch: usize,
                c: usize,
                k: usize,
            ) -> bool {
                assert!(matches!(k, 2 | 3));
                assert_eq!(input.len(), (k - 1) * pitch + 2 * out.len() + (k - 2) * c);
                self.0.fetch_add(out.len(), Ordering::Relaxed);
                for (col, dst) in out.chunks_exact_mut(c).enumerate() {
                    for (j, d) in dst.iter_mut().enumerate() {
                        *d = i8::MIN;
                        for y in 0..k {
                            for x in 0..k {
                                *d = (*d).max(input[y * pitch + (2 * col + x) * c + j]);
                            }
                        }
                    }
                }
                true
            }
        }
        for (w, c, k, py, px, sy) in [
            (1, 8, 3, 1, 2, 2),
            (3, 16, 3, 1, 1, 2),
            (9, 24, 3, 1, 1, 2),
            (11, 32, 3, 2, 4, 1),
            (8, 8, 2, 0, 0, 2),
            (9, 16, 2, 3, 1, 3),
        ] {
            let h = 9;
            let n = h * w * c;
            let ow = (w + 2 * px - k) / 2 + 1;
            let oh = (h + 2 * py - k) / sy + 1;
            let op = Op::Pool {
                src: span(0, n),
                dst: span(n, oh * ow * c),
                hwc: [h, w, c].map(|v| v as u32),
                kernel: [k as u32; 2],
                stride: [sy as u32, 2],
                pad: [py as u32, px as u32],
            };
            let mut a: Vec<_> = (0..n + oh * ow * c + 16)
                .map(|i| (i * 31 + i / 13) as i8)
                .collect();
            let mut expected = a.clone();
            op.execute_with(&[], Rounding::HalfUp, &mut expected, &Portable, &Serial)
                .unwrap();
            let backend = Strips(AtomicUsize::new(0));
            op.execute_with(&[], Rounding::HalfUp, &mut a, &backend, &Threads)
                .unwrap();
            assert_eq!(a, expected);
            let rows = (0..oh)
                .filter(|&y| y * sy >= py && y * sy + k <= h + py)
                .count();
            let cols = (0..ow)
                .filter(|&x| x * 2 >= px && x * 2 + k <= w + px)
                .count();
            assert_eq!(backend.0.load(Ordering::Relaxed), rows * cols * c);
        }
    }

    #[test]
    fn row_maxima_cover_padded_corners_and_partial_channels() {
        for (w, c, k, py, px, sy, sx) in [
            (9, 16, 2, 0, 0, 1, 1),
            (4, 7, 5, 2, 2, 2, 1),
            (1, 16, 1, 2, 3, 1, 1),
            (3, 32, 5, 2, 1, 1, 1),
            (7, 13, 3, 0, 2, 2, 2),
        ] {
            let h = 7;
            let n = h * w * c;
            let ow = (w + 2 * px - k) / sx + 1;
            let oh = (h + 2 * py - k) / sy + 1;
            let op = Op::Pool {
                src: span(0, n),
                dst: span(n, oh * ow * c),
                hwc: [h, w, c].map(|v| v as u32),
                kernel: [k as u32; 2],
                stride: [sy as u32, sx as u32],
                pad: [py as u32, px as u32],
            };
            let mut a: Vec<_> = (0..n + oh * ow * c)
                .map(|i| (i * 127 + i / 11) as i8)
                .collect();
            op.execute_with(&[], Rounding::HalfEven, &mut a, &Portable, &Threads)
                .unwrap();
            for (p, pixel) in a[n..].chunks_exact(c).enumerate() {
                for (ch, &v) in pixel.iter().enumerate() {
                    let mut expected = i8::MIN;
                    for dy in 0..k {
                        for dx in 0..k {
                            let y = (p / ow * sy + dy).wrapping_sub(py);
                            let x = (p % ow * sx + dx).wrapping_sub(px);
                            if y < h && x < w {
                                expected = expected.max(a[(y * w + x) * c + ch]);
                            }
                        }
                    }
                    assert_eq!(v, expected);
                }
            }
        }
    }

    #[test]
    fn temporal_cache_checks_both_spans_before_moving_bytes() {
        use crate::qgraph::wide::WideOp;
        for (src, dst) in [
            (span(0, 0), span(4, 4)),
            (span(0, 4), span(5, 3)),
            (span(0, 2), span(1, 5)),
            (span(5, 3), span(4, 4)),
            (span(8, 1), span(0, 4)),
            (span(1, 2), span(5, 4)),
        ] {
            let mut arena = [1, 2, 3, 4, 5, 6, 7, 8];
            let before = arena;
            assert!(
                Op::Wide(WideOp::StreamingCache { src, dst })
                    .execute(&[], Rounding::HalfEven, &mut arena)
                    .is_err()
            );
            assert_eq!(arena, before);
        }
    }

    #[test]
    fn three_frame_average_matches_every_signed_byte_sum() {
        let sums = -384i32..=381;
        let c = sums.clone().count();
        let n = 6 * c;
        let mut data = vec![0i8; n + 2 * c];
        for (ch, sum) in sums.clone().enumerate() {
            for t in 0..3 {
                let value = sum.div_euclid(3) + i32::from((t as i32) < sum.rem_euclid(3));
                data[t * c + ch] = i8::try_from(value).unwrap();
                data[(t + 4) * c - 1 - ch] = i8::try_from(value).unwrap();
            }
        }
        for factor in [1. / 3., 2. / 3., 1. / 6.] {
            let op = Op::AveragePool {
                src: span(0, n),
                dst: span(n, 2 * c),
                hwc: [2, 3, c as u32],
                kernel: [1, 3],
                stride: [1, 1],
                factor,
            };
            for mode in [Rounding::HalfEven, Rounding::HalfUp] {
                op.execute_with(&[], mode, &mut data, &Portable, &Threads)
                    .unwrap();
                for (sum, &value) in sums.clone().chain(sums.clone().rev()).zip(&data[n..]) {
                    assert_eq!(value, mode.to_i8(sum as f32 * factor));
                }
            }
        }
    }

    #[test]
    fn scaled_three_by_two_pool_preserves_every_signed_sum() {
        use crate::qgraph::{third_of_six, wide::round_f32};
        for sum in 6 * i32::from(i16::MIN)..=6 * i32::from(i16::MAX) {
            let v = third_of_six(|i| sum.div_euclid(6) + i32::from((i as i32) < sum.rem_euclid(6)));
            let expected = sum as f32 * (1. / 3.);
            // The P4 QACC uses three signed multiplies per tap. Any ties
            // in the fixed-point product are already beyond saturation.
            let wide = (i64::from(sum) * (3 * 29127) + (1 << 17)) >> 18;
            assert_eq!(wide.clamp(-32768, 32767), i64::from(v.clamp(-32768, 32767)));
            if (-768..=762).contains(&sum) {
                let byte = (sum * (114 + 114 + 113) + 512) >> 10;
                assert_eq!(byte.clamp(-128, 127), v.clamp(-128, 127));
            }
            for mode in [Rounding::HalfEven, Rounding::HalfUp] {
                assert_eq!(v.clamp(-32768, 32767) as i16, round_f32(expected, mode));
                assert_eq!(v.clamp(-128, 127) as i8, mode.to_i8(expected));
            }
        }
    }

    #[test]
    fn average_strips_keep_the_input_pitch_across_a_worker_split() {
        use crate::qgraph::{AveragePair, AverageStrip, BlockKernel};
        use core::sync::atomic::{AtomicUsize, Ordering};
        struct Check(AtomicUsize);
        impl BlockKernel for Check {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn average_strip(&self, s: AverageStrip<'_>, out: &mut [i8]) -> bool {
                assert!(s.kind == AveragePair::Quarter);
                assert_eq!(s.pixel, 16);
                assert_eq!(s.pitch, 11 * 16);
                assert_eq!(s.input.len(), s.pitch + 2 * out.len());
                self.0.fetch_add(out.len(), Ordering::Relaxed);
                for (i, dest) in out.iter_mut().enumerate() {
                    let x = i + i / s.pixel * s.pixel;
                    let sum: i32 = [0, s.pixel, s.pitch, s.pitch + s.pixel]
                        .map(|k| i32::from(s.input[x + k]))
                        .into_iter()
                        .sum();
                    *dest = s.rounding.to_i8(sum as f32 * 0.25);
                }
                true
            }
        }
        let n = 8 * 11 * 16;
        let bytes = 3 * 5 * 16;
        let op = Op::AveragePool {
            src: span(0, n),
            dst: span(n, bytes),
            hwc: [8, 11, 16],
            kernel: [2, 2],
            stride: [3, 2],
            factor: 0.25,
        };
        for rounding in [Rounding::HalfUp, Rounding::HalfEven] {
            let mut data: Vec<_> = (0..n + bytes).map(|i| (i * 59 + i / 5) as i8).collect();
            let mut expected = data.clone();
            let check = Check(AtomicUsize::new(0));
            op.execute_with(&[], rounding, &mut expected, &Portable, &Serial)
                .unwrap();
            op.execute_with(&[], rounding, &mut data, &check, &Threads)
                .unwrap();
            assert_eq!(check.0.load(Ordering::Relaxed), bytes);
            assert_eq!(data, expected);
        }
    }

    #[test]
    fn byte_pool_can_split_partway_through_the_only_output_row() {
        let n = 3 * 10 * 7;
        let mut data: Vec<_> = (0..n + 35).map(|i| (i * 37 + i / 13) as i8).collect();
        let op = Op::AveragePool {
            src: span(0, n),
            dst: span(n, 35),
            hwc: [3, 10, 7],
            kernel: [3, 2],
            stride: [3, 2],
            factor: 1. / 3.,
        };
        op.execute_with(&[], Rounding::HalfEven, &mut data, &Portable, &Threads)
            .unwrap();
        for i in 0..35 {
            let start = (i / 7) * 14 + i % 7;
            let sum: f32 = [0, 7, 70, 77, 140, 147]
                .iter()
                .map(|offset| f32::from(data[start + offset]))
                .sum();
            assert_eq!(data[n + i], Rounding::HalfEven.to_i8(sum * (1. / 3.)));
        }
    }

    #[test]
    fn wide_average_keeps_the_original_channels_and_spatial_origin() {
        use crate::qgraph::wide::WideOp;
        for (h, w, c, kh, kw) in [(1usize, 11, 40, 1, 11), (3, 9, 16, 3, 2), (5, 4, 7, 2, 3)] {
            let n = 2 * h * w * c;
            let count = (h - kh + 1) * (w - kw + 1) * c;
            let factor = if (kh, kw) == (3, 2) { 1. / 3. } else { 0.125 };
            let op = Op::Wide(WideOp::Average {
                src: span(0, n),
                dst: span(n, 2 * count),
                hwc: [h as u32, w as u32, c as u32],
                kernel: [kh as u32, kw as u32],
                stride: [1, 1],
                factor,
            });
            let mut data = vec![0i8; n + 2 * count];
            let value = |i: usize| (i * 43 % 799) as i16 - 400;
            for (i, bytes) in data[..n].chunks_exact_mut(2).enumerate() {
                bytes.copy_from_slice(bytemuck::cast_slice(&value(i).to_le_bytes()));
            }
            op.execute_with(&[], Rounding::HalfEven, &mut data, &Portable, &Threads)
                .unwrap();
            for (i, bytes) in data[n..].chunks_exact(2).enumerate() {
                let y = (i / c) / (w - kw + 1);
                let x = (i / c) % (w - kw + 1);
                let mut sum = 0;
                for dy in 0..kh {
                    for dx in 0..kw {
                        sum += i32::from(value(((y + dy) * w + x + dx) * c + i % c));
                    }
                }
                assert_eq!(
                    i16::from_le_bytes([bytes[0] as u8, bytes[1] as u8]),
                    libm::rintf(sum as f32 * factor) as i16
                );
            }
        }
    }

    #[test]
    fn split_wide_convolutions_keep_pixel_origins_and_signed_dot_products() {
        use crate::qgraph::{BlockKernel, wide::WideOp};
        struct ScalarDots;
        impl BlockKernel for ScalarDots {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn wide_dot(&self, x: &[u8], w: &[u8], [aw, ww]: [usize; 2]) -> Option<i64> {
                let value = |v: &[u8]| match v {
                    [a] => i64::from(*a as i8),
                    [a, b] => i64::from(i16::from_le_bytes([*a, *b])),
                    _ => panic!(),
                };
                assert_eq!(x.len() / aw, w.len() / ww);
                Some(
                    x.chunks_exact(aw)
                        .zip(w.chunks_exact(ww))
                        .map(|(a, b)| value(a) * value(b))
                        .sum(),
                )
            }
        }
        for (aw, ww) in [(2, 2), (2, 1), (1, 1), (1, 2)] {
            let n = 9 * 16 * aw;
            let output = 9 * 6 * aw;
            let weight = 6 * 3 * 8 * ww;
            let mut data: Vec<u8> = (0..weight).map(|i| (i * 331) as u8).collect();
            data.extend_from_slice(&[0; 48]);
            data.extend_from_slice(&[if ww + aw == 4 { 20 } else { 12 }; 6]);
            let op = Op::Wide(WideOp::Conv {
                src: span(0, n),
                dst: span(n, output),
                filter: span(0, weight),
                bias: span(weight, 48),
                shifts: span(weight + 48, 6),
                hwc: [1, 9, 16],
                kernel: [1, 3],
                pad: [0, 2],
                stride: [1, 1],
                groups: 2,
                relu: false,
                weight8: ww == 1,
                activation8: aw == 1,
                dilation: 2,
            });
            let mut actual: Vec<i8> = (0..n + output + 1).map(|i| (i * 71) as i8).collect();
            let mut expected = actual.clone();
            op.execute(&data, Rounding::HalfEven, &mut expected)
                .unwrap();
            op.execute_with(
                &data,
                Rounding::HalfEven,
                &mut actual,
                &ScalarDots,
                &Threads,
            )
            .unwrap();
            assert_eq!(actual, expected);
        }
    }

    fn compare(op: Op, input: usize, output: usize, oc: usize, weights: usize) {
        let mut bank = vec![0u32; (5 * oc + weights).div_ceil(4)];
        let data = bytemuck::cast_slice_mut::<_, u8>(&mut bank);
        for (i, b) in data[4 * oc..4 * oc + weights].iter_mut().enumerate() {
            *b = ((i * 7 % 13) as i8 - 6) as u8;
        }
        data[4 * oc + weights..][..oc].fill(5);
        let mut serial: Vec<i8> = (0..input + output)
            .map(|i| (i * 17 % 121) as i8 - 60)
            .collect();
        let mut parallel = serial.clone();
        op.execute(data, Rounding::HalfUp, &mut serial).unwrap();
        op.execute_with(data, Rounding::HalfUp, &mut parallel, &Portable, &Threads)
            .unwrap();
        assert_eq!(parallel, serial);
    }
    #[test]
    fn deferred_lookup_runs_once_per_band_after_saturation() {
        use crate::qgraph::{BlockKernel, Lookup};
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct Deferred {
            accept: bool,
            calls: AtomicUsize,
        }
        impl BlockKernel for Deferred {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn prefer_band_lookup(&self, _: Lookup<'_>, _: &[i8]) -> bool {
                true
            }
            fn lookup_in_place(&self, table: Lookup<'_>, values: &mut [i8]) -> bool {
                self.calls.fetch_add(1, Ordering::Relaxed);
                if self.accept {
                    for x in values {
                        *x = table.apply(*x);
                    }
                }
                self.accept
            }
        }
        for oc in [17, 32] {
            let (h, w, ic) = (7, 4, 19);
            let input = h * w * ic;
            let n = ic * oc;
            let src = span(0, input);
            let dst = span(input, h * w * oc);
            let weights = span(4 * oc, n);
            let bias = span(0, 4 * oc);
            let shifts = span(4 * oc + n, oc);
            let offset = (5 * oc + n).next_multiple_of(4);
            let lut = Some(span(offset + 3, 1021));
            let mut bank = vec![0u32; offset / 4 + 256];
            let data = bytemuck::cast_slice_mut::<_, u8>(&mut bank);
            for (i, b) in data[4 * oc..4 * oc + n].iter_mut().enumerate() {
                *b = (i * 17) as u8;
            }
            data[4 * oc + n..][..oc].fill(7);
            for (i, word) in data[offset..].chunks_exact_mut(4).enumerate() {
                word[3] = (3 * i + 17) as u8;
            }
            for op in [
                Op::Conv {
                    src,
                    dst,
                    weights,
                    bias,
                    shifts,
                    hwc: [h as u32, w as u32, ic as u32],
                    kernel: [1; 2],
                    stride: [1; 2],
                    pad: [0; 2],
                    groups: 1,
                    lut,
                },
                Op::JoinedPointwise {
                    sources: [
                        span(0, 3 * h * w),
                        span(3 * h * w, 16 * h * w),
                        span(0, 0),
                        span(0, 0),
                    ],
                    channels: [3, 16, 0, 0],
                    upsample: 0,
                    spatial: [h as u32, w as u32],
                    dst,
                    weights,
                    bias,
                    shifts,
                    lut,
                },
            ] {
                let initial: Vec<i8> = (0..input + h * w * oc).map(|i| (i * 13) as i8).collect();
                let mut expected = initial.clone();
                op.execute(data, Rounding::HalfUp, &mut expected).unwrap();
                for accept in [false, true] {
                    let kernel = Deferred {
                        accept,
                        calls: AtomicUsize::new(0),
                    };
                    let mut actual = initial.clone();
                    op.execute_with(data, Rounding::HalfUp, &mut actual, &kernel, &Threads)
                        .unwrap();
                    assert_eq!(kernel.calls.load(Ordering::Relaxed), 2);
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn global_average_indexes_the_full_input_from_each_channel_band() {
        for channels in [7, 17, 32, 64] {
            let pixels = 5;
            let n = channels * pixels;
            let mut arena: Vec<i8> = (0..n + channels).map(|i| (i * 37) as i8).collect();
            let input = arena[..n].to_vec();
            let op = Op::GlobalAverage {
                src: span(0, n),
                dst: span(n, channels),
                factor: 0.5,
            };
            for rounding in [Rounding::HalfUp, Rounding::HalfEven] {
                if channels % 16 == 0 {
                    op.execute_with(&[], rounding, &mut arena, &Portable, &Threads)
                        .unwrap();
                } else {
                    op.execute(&[], rounding, &mut arena).unwrap();
                }
                for c in 0..channels {
                    let sum: i32 = (0..pixels)
                        .map(|p| i32::from(input[p * channels + c]))
                        .sum();
                    assert_eq!(arena[n + c], rounding.to_i8(sum as f32 * 0.5));
                }
            }
        }
    }

    #[test]
    fn channel_sums_preserve_fractional_scales_and_signed_ties() {
        struct Sums;
        impl crate::qgraph::BlockKernel for Sums {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn sum_channels(&self, values: &[i8], stride: usize, sums: &mut [i32; 16]) -> bool {
                for x in values.chunks(stride) {
                    for (s, &v) in sums.iter_mut().zip(x) {
                        *s += i32::from(v);
                    }
                }
                true
            }
        }
        let mut input: Vec<i8> = (0..17 * 32).map(|i| (i * 37 + i / 11) as i8).collect();
        input.resize(18 * 32, 0);
        for factor in [
            0.125,
            0.5,
            1. / 7.,
            1.,
            -0.125,
            1. / 8388608.,
            1. / 16777216.,
        ] {
            let op = Op::GlobalAverage {
                src: span(0, 17 * 32),
                dst: span(17 * 32, 32),
                factor,
            };
            for mode in [Rounding::HalfEven, Rounding::HalfUp] {
                let mut expected = input.clone();
                let mut actual = input.clone();
                op.execute(&[], mode, &mut expected).unwrap();
                op.execute_with(&[], mode, &mut actual, &Sums, &Threads)
                    .unwrap();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn pointwise_layer_keeps_absolute_pixels_in_split_and_odd_bands() {
        use crate::qgraph::{BlockKernel, PointwiseLayer};
        use core::sync::atomic::{AtomicUsize, Ordering};
        struct Bands(AtomicUsize);
        impl BlockKernel for Bands {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn pointwise_layer(&self, layer: &PointwiseLayer<'_>, out: &mut [i8]) -> bool {
                assert!(layer.shifts.len().is_multiple_of(16));
                self.groups(layer, out)
            }
            fn pointwise_prefix(&self, layer: &PointwiseLayer<'_>, out: &mut [i8]) -> bool {
                assert_eq!(layer.rounding, Rounding::HalfEven);
                assert!(!layer.shifts.len().is_multiple_of(16));
                self.groups(layer, out)
            }
        }
        impl Bands {
            fn groups(&self, layer: &PointwiseLayer<'_>, out: &mut [i8]) -> bool {
                self.0.fetch_add(1, Ordering::Relaxed);
                let ic = layer.input_channels;
                let oc = layer.shifts.len();
                assert_eq!(layer.input.len() / ic, out.len() / oc);
                for (pixel, cell) in layer.input.chunks_exact(ic).zip(out.chunks_exact_mut(oc)) {
                    for (j, x) in cell[..oc / 16 * 16].iter_mut().enumerate() {
                        let weights = &layer.weights[j / 16 * 16 * ic..];
                        let suffixes = if layer.rounding == Rounding::HalfUp {
                            j / 16
                        } else {
                            0
                        };
                        let mut sum = layer.bias[j + suffixes];
                        for (i, &v) in pixel.iter().enumerate() {
                            sum += i32::from(v) * i32::from(weights[16 * i + j % 16]);
                        }
                        *x = crate::quant::requantize(sum, layer.shifts[j], layer.rounding);
                    }
                }
                true
            }
        }
        for (h, w, oc) in [
            (3, 5, 32usize),
            (4, 3, 32),
            (1, 7, 32),
            (3, 5, 34),
            (1, 7, 42),
        ] {
            let ic = 16;
            let pixels = h * w;
            let mut data: Vec<i8> = (0..pixels * (ic + oc)).map(|v| (v * 13) as i8).collect();
            for mode in [Rounding::HalfEven, Rounding::HalfUp] {
                let bias_bytes = if mode == Rounding::HalfUp {
                    if !oc.is_multiple_of(16) {
                        continue;
                    }
                    2 * 68
                } else {
                    oc * 4
                };
                let offset = ic * oc + bias_bytes;
                let mut bank = vec![0u32; (offset + oc).div_ceil(4)];
                let raw: &mut [u8] = bytemuck::cast_slice_mut(&mut bank);
                for (i, x) in raw[..ic * oc].iter_mut().enumerate() {
                    *x = (i * 17) as u8;
                }
                if mode == Rounding::HalfUp {
                    raw[ic * oc + 64..ic * oc + 68].fill(255);
                    raw[offset - 4..offset].fill(255);
                }
                raw[offset..].fill(9);
                let op = Op::Conv {
                    src: span(0, pixels * ic),
                    dst: span(pixels * ic, pixels * oc),
                    weights: span(0, ic * oc),
                    bias: span(ic * oc, bias_bytes),
                    shifts: span(offset, oc),
                    hwc: [h as u32, w as u32, ic as u32],
                    kernel: [1; 2],
                    stride: [1; 2],
                    pad: [0; 2],
                    groups: 1,
                    lut: None,
                };
                let mut expected = data.clone();
                op.execute(raw, mode, &mut expected).unwrap();
                let bands = Bands(AtomicUsize::new(0));
                op.execute_with(raw, mode, &mut data, &bands, &Threads)
                    .unwrap();
                assert_eq!(data, expected);
                assert_eq!(bands.0.load(Ordering::Relaxed), 2);
                if mode == Rounding::HalfUp {
                    // One finite limit keeps the entire layer on the per-block path.
                    raw[offset - 1] = 0;
                    op.execute_with(raw, mode, &mut data, &bands, &Threads)
                        .unwrap();
                    assert_eq!(data, expected);
                    assert_eq!(bands.0.load(Ordering::Relaxed), 2);
                    raw[offset - 1] = 255;
                }
                // Do not offer an unchecked accumulator to the layer kernel.
                raw[ic * oc..ic * oc + 4].copy_from_slice(&i32::MIN.to_le_bytes());
                assert_eq!(
                    op.execute_with(raw, mode, &mut data, &bands, &Threads),
                    Err(Error::InvalidQuantization)
                );
                assert_eq!(bands.0.load(Ordering::Relaxed), 2);
            }
        }
    }

    #[test]
    fn convolutions_keep_absolute_padding_and_local_output_offsets() {
        // Height, width, kernel, stride, padding. Exercise both temporal halos
        // and odd pointwise maps whose split lands inside an image row.
        for (h, w, [kh, kw], [sy, sx], [py, px]) in [
            (9, 9, [3, 3], [1, 1], [0, 0]),
            (8, 9, [3, 3], [1, 1], [1, 1]),
            (9, 9, [3, 3], [2, 2], [1, 1]),
            (8, 9, [3, 3], [2, 2], [0, 0]),
            (1, 14, [1, 5], [1, 2], [0, 0]),
            (1, 18, [1, 3], [1, 2], [0, 0]),
            (5, 7, [1, 1], [1, 1], [0, 0]),
        ] {
            for (ic, oc, g, aligned) in [
                (16, 19, 1, false),
                (17, 17, 17, false),
                (3, 13, 1, true),
                (3, 32, 1, true),
                (3, 24, 1, true),
            ] {
                let input = h * w * ic;
                let output = ((h + 2 * py - kh) / sy + 1) * ((w + 2 * px - kw) / sx + 1) * oc;
                let taps: usize = kh * kw * ic / g;
                let n = if aligned {
                    taps.next_multiple_of(16) * oc.next_multiple_of(16)
                } else {
                    taps * oc
                };
                let src = span(0, input);
                let dst = span(input, output);
                let weights = span(4 * oc, n);
                let bias = span(0, 4 * oc);
                let shifts = span(4 * oc + n, oc);
                let hwc = [h as u32, w as u32, ic as u32];
                let kernel = [kh as u32, kw as u32];
                let stride = [sy as u32, sx as u32];
                let pad = [py as u32, px as u32];
                let op = if aligned {
                    Op::AlignedConv {
                        src,
                        dst,
                        weights,
                        bias,
                        shifts,
                        hwc,
                        kernel,
                        stride,
                        pad,
                        groups: g as u32,
                        lut: None,
                    }
                } else {
                    Op::Conv {
                        src,
                        dst,
                        weights,
                        bias,
                        shifts,
                        hwc,
                        kernel,
                        stride,
                        pad,
                        groups: g as u32,
                        lut: None,
                    }
                };
                compare(op, input, output, oc, n);
            }
        }
    }
    #[test]
    fn joined_sources_keep_their_own_resolution_on_both_bands() {
        for (h, upsample) in [(7, 0), (6, 1), (10, 2), (6, 3)] {
            let (w, oc) = (4, 17);
            let lengths = [3, 16].map(|c| h * w * c);
            let a = lengths[0] / if upsample & 1 != 0 { 4 } else { 1 };
            let b = lengths[1] / if upsample & 2 != 0 { 4 } else { 1 };
            let output = h * w * oc;
            let n = 19 * oc;
            let op = Op::JoinedPointwise {
                sources: [span(0, a), span(a, b), span(0, 0), span(0, 0)],
                channels: [3, 16, 0, 0],
                upsample,
                spatial: [h as u32, w as u32],
                dst: span(a + b, output),
                weights: span(4 * oc, n),
                bias: span(0, 4 * oc),
                shifts: span(4 * oc + n, oc),
                lut: None,
            };
            compare(op, a + b, output, oc, n);
        }
    }
    #[test]
    fn wide_lookup_keeps_ties_endpoints_and_split_origins() {
        use crate::qgraph::wide::{Binary, Operand, WideOp};
        let n = 65536;
        let mut arena = vec![0i8; 4 * n];
        for (chunk, v) in arena.chunks_exact_mut(2).zip(i16::MIN..=i16::MAX) {
            chunk.copy_from_slice(bytemuck::cast_slice(&v.to_le_bytes()));
        }
        for intervals in [1usize, 2048, 65536] {
            let table: Vec<u8> = (0..=intervals)
                .flat_map(|i| (i as u16).to_le_bytes())
                .collect();
            let op = Op::Wide(WideOp::Lookup {
                src: span(0, 2 * n),
                dst: span(2 * n, 2 * n),
                table: span(0, table.len()),
            });
            for mode in [Rounding::HalfEven, Rounding::HalfUp] {
                op.execute_with(&table, mode, &mut arena, &Portable, &Threads)
                    .unwrap();
                let step = n / intervals;
                for (i, v) in bytemuck::cast_slice::<i8, u8>(&arena[2 * n..])
                    .chunks_exact(2)
                    .enumerate()
                {
                    let floor = i / step;
                    let r = i % step;
                    let up = r * 2 > step
                        || r * 2 == step && (mode == Rounding::HalfUp || floor % 2 == 1);
                    assert_eq!(
                        u16::from_le_bytes([v[0], v[1]]) as usize,
                        floor + usize::from(up)
                    );
                }
            }
        }
        // Second worker starts inside the seven-element periodic operand.
        let bytes = 7 * 5 * 2;
        for kind in [Binary::Add, Binary::Sub, Binary::Mul, Binary::Div] {
            let op = Op::Wide(WideOp::Binary {
                left: span(0, bytes),
                right: Operand::Constant(span(0, 14)),
                dst: span(bytes, bytes),
                kind,
                factor: 0.005,
            });
            let mut actual: Vec<i8> = (0..bytes * 2).map(|i| (i * 31) as i8).collect();
            let mut expected = actual.clone();
            let b: Vec<u8> = (1i16..=7).flat_map(|i| (i * 113).to_le_bytes()).collect();
            op.execute(&b, Rounding::HalfEven, &mut expected).unwrap();
            op.execute_with(&b, Rounding::HalfEven, &mut actual, &Portable, &Threads)
                .unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn averaging_two_planes_rounds_all_signed_pairs_in_both_bands() {
        use crate::qgraph::tensor::TensorOp;
        let n = 256 * 256;
        let mut data = vec![0; 3 * n];
        for i in 0..n {
            data[i] = (i / 256) as i8;
            data[n + i] = i as i8;
        }
        let op = Op::Tensor(TensorOp::Reduce {
            src: span(0, n * 2),
            dst: span(n * 2, n),
            axis_len: 2,
            inner: n as u32,
            wide: false,
            factor: 0.5,
        });
        for rounding in [Rounding::HalfEven, Rounding::HalfUp] {
            op.execute_with(&[], rounding, &mut data, &Portable, &Threads)
                .unwrap();
            for i in 0..n {
                let sum = f32::from(data[i]) + f32::from(data[n + i]);
                assert_eq!(data[2 * n + i], rounding.to_i8(sum * 0.5));
            }
        }
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn signed_clip_keeps_the_last_halfwords_after_both_bands() {
        use crate::qgraph::tensor::TensorOp;

        for samples in [1, 7, 8, 17, 32, 53, 256] {
            let size = samples * 2;
            let op = Op::Tensor(TensorOp::Clip {
                src: span(1, size),
                dst: span(2 + size, size),
                low: -113,
                high: 1093,
            });
            let mut data = [77i8; 1028];
            for i in 0..samples {
                let x = [i16::MIN, -114, -113, -1, 0, 1092, 1093, 1094, i16::MAX][i % 9];
                data[1 + 2 * i..][..2].copy_from_slice(&x.to_le_bytes().map(|b| b as i8));
            }
            let mut serial = data;
            op.execute_with(&[], Rounding::HalfEven, &mut serial, &Portable, &Serial)
                .unwrap();
            if samples >= 16 {
                op.execute_with(&[], Rounding::HalfEven, &mut data, &Portable, &Threads)
                    .unwrap();
                assert_eq!(data, serial);
            }
            let bytes: &[u8] = bytemuck::cast_slice(&serial);
            let sample = |off: usize| i16::from_le_bytes([bytes[off], bytes[off + 1]]);
            for i in 0..samples {
                assert_eq!(
                    sample(2 + size + 2 * i),
                    sample(1 + 2 * i).clamp(-113, 1093)
                );
            }
            assert_eq!((bytes[1 + size], bytes[2 + 2 * size]), (77, 77));
        }
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn pair_broadcasts_keep_both_axes_the_rounding_mode_and_the_worker_origin() {
        use crate::qgraph::{
            tensor::TensorOp,
            wide::{Binary, Operand},
        };
        let n = 3 * 5 * 7 * 2;
        let dense = [0, 70, 14, 2, 1];
        let mut data = vec![0i8; 1 + 4 * n + 2 * 7];
        let a = span(1, 2 * n);
        let dst = span(1 + 2 * n + 2 * 7, 2 * n);
        let values = [8194i16, -32768, 32767, -3, 16384, -1, 8194];
        for (dst, word) in data[1..].chunks_exact_mut(2).zip(values.iter().cycle()) {
            dst.copy_from_slice(bytemuck::cast_slice(&word.to_le_bytes()));
        }
        for per_pair in [false, true] {
            let steps = if per_pair {
                [0, 0, 0, 1, 0]
            } else {
                [0, 2, 0, 0, 1]
            };
            let b = span(1 + 2 * n, if per_pair { 14 } else { 12 });
            for (left, right, lhs, rhs) in [(a, b, dense, steps), (b, a, steps, dense)] {
                for kind in [Binary::Add, Binary::Mul, Binary::Sub] {
                    let op = Op::Tensor(TensorOp::Broadcast {
                        left,
                        right: Operand::Tensor(right),
                        dst,
                        shape: [1, 3, 5, 7, 2],
                        lhs,
                        rhs,
                        kind,
                        wide: true,
                        scale: 1. / 65536.,
                    });
                    for round in [Rounding::HalfEven, Rounding::HalfUp] {
                        data[dst.start as usize..].fill(99);
                        op.execute_with(&[], round, &mut data, &Portable, &Threads)
                            .unwrap();
                        for (i, bytes) in data[dst.start as usize..].chunks_exact(2).enumerate() {
                            let j = if per_pair {
                                i / 2 % 7
                            } else {
                                i / 70 * 2 + i % 2
                            };
                            let x = values[i % 7];
                            let y = values[j];
                            let expected = match kind {
                                Binary::Add => x.saturating_add(y),
                                Binary::Sub if left == a => x.saturating_sub(y),
                                Binary::Sub => y.saturating_sub(x),
                                Binary::Mul => {
                                    let v = (i32::from(x) * i32::from(y)) as f32 / 65536.;
                                    match round {
                                        Rounding::HalfEven => v.round_ties_even() as i16,
                                        Rounding::HalfUp => (v + 0.5).floor() as i16,
                                    }
                                }
                                _ => unreachable!(),
                            };
                            assert_eq!(
                                bytemuck::cast_slice::<i8, u8>(bytes),
                                expected.to_le_bytes()
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn softmax_and_quantization_keep_row_order_across_odd_splits() {
        use crate::qgraph::tensor::TensorOp;
        let table: [f32; 512] = core::array::from_fn(|i| {
            let distance = if i < 256 { i } else { (i - 256) * 256 };
            (-(distance as f32) / 4096.).exp()
        });
        for w in [1, 12, 33] {
            let n = 5 * w;
            let mut data = vec![0i8; 1 + 8 * n];
            let values: Vec<i16> = (0..n)
                .map(|i| match i % 7 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    _ => (i * 4991) as i16,
                })
                .collect();
            for (dst, v) in data[1..].chunks_exact_mut(2).zip(&values) {
                dst.copy_from_slice(bytemuck::cast_slice(&v.to_le_bytes()));
            }
            let scores = span(1 + 2 * n, 4 * n);
            let softmax = Op::Tensor(TensorOp::Softmax16 {
                src: span(1, 2 * n),
                dst: scores,
                width: w as u32,
                tables: span(0, 2048),
            });
            let quantize = Op::Tensor(TensorOp::Quantize16 {
                src: scores,
                dst: span(1 + 6 * n, 2 * n),
                scale: 16384.,
            });
            for op in [softmax, quantize] {
                op.execute_with(
                    bytemuck::cast_slice(&table),
                    Rounding::HalfEven,
                    &mut data,
                    &Portable,
                    &Threads,
                )
                .unwrap();
            }
            for (i, row) in values.chunks_exact(w).enumerate() {
                let peak = i32::from(*row.iter().max().unwrap());
                let exps: Vec<_> = row
                    .iter()
                    .map(|&v| {
                        let diff = (peak - i32::from(v)) as usize;
                        table[diff % 256] * table[256 + diff / 256]
                    })
                    .collect();
                let inv = 1. / exps.iter().sum::<f32>();
                for (j, e) in exps.into_iter().enumerate() {
                    let p = e * inv;
                    let k = i * w + j;
                    let f = &data[1 + 2 * n + 4 * k..][..4];
                    let q = &data[1 + 6 * n + 2 * k..][..2];
                    assert_eq!(bytemuck::cast_slice::<i8, u8>(f), p.to_le_bytes());
                    assert_eq!(
                        bytemuck::cast_slice::<i8, u8>(q),
                        ((p * 16384.).round_ties_even() as i16).to_le_bytes()
                    );
                }
            }
        }
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn tensor_bands_keep_broadcast_strides_and_bilinear_pixel_positions() {
        use crate::qgraph::{
            tensor::TensorOp,
            wide::{Binary, Operand},
        };
        let n = 3 * 5 * 7;
        let mut data: Vec<i8> = (0..n * 2).map(|i| (i * 37 + 31) as i8).collect();
        let bank = [128u8, 43, 0, 66, 255];
        let op = Op::Tensor(TensorOp::Broadcast {
            left: span(0, n),
            right: Operand::Constant(span(0, 5)),
            dst: span(n, n),
            shape: [1, 1, 3, 5, 7],
            lhs: [0, 0, 35, 7, 1],
            rhs: [0, 0, 0, 1, 0],
            kind: Binary::Mul,
            wide: false,
            scale: 1.0 / 64.0,
        });
        op.execute_with(&bank, Rounding::HalfEven, &mut data, &Portable, &Threads)
            .unwrap();
        for i in 0..n {
            let v = f32::from(data[i]) * f32::from(bank[i / 7 % 5] as i8) / 64.;
            assert_eq!(data[n + i], Rounding::HalfEven.to_i8(v));
        }
        let upsample = Op::Tensor(TensorOp::Bilinear {
            src: span(0, 2 * 3 * 7),
            dst: span(n, n),
            hwc: [2, 3, 7],
            output: [3, 5],
        });
        let mut expected = data.clone();
        upsample
            .execute(&[], Rounding::HalfEven, &mut expected)
            .unwrap();
        upsample
            .execute_with(&[], Rounding::HalfEven, &mut data, &Portable, &Threads)
            .unwrap();
        assert_eq!(expected, data);
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn signed_row_mixing_keeps_single_rounding_and_uses_only_exact_taps() {
        use crate::qgraph::{
            BlockKernel,
            tensor::TensorOp,
            wide::{Binary, Operand},
        };
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct Mixer(AtomicUsize);
        impl BlockKernel for Mixer {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn mix_i8(&self, inputs: &[(&[i8], i8)], shift: u8, out: &mut [i8]) -> bool {
                assert!(matches!(inputs.len(), 1 | 4));
                assert!(inputs.iter().all(|(x, _)| x.len() == out.len()));
                self.0.fetch_add(1, Ordering::Relaxed);
                for (j, dst) in out.iter_mut().enumerate() {
                    let sum: i32 = inputs
                        .iter()
                        .map(|(x, t)| i32::from(x[j]) * i32::from(*t))
                        .sum();
                    *dst = Rounding::HalfEven.to_i8(sum as f32 / (1u32 << shift) as f32);
                }
                true
            }
            fn bilinear_q8(
                &self,
                rows: &[(&[i8], u8); 4],
                round: Rounding,
                out: &mut [i8],
            ) -> bool {
                assert_eq!(rows.iter().map(|(_, t)| u16::from(*t)).sum::<u16>(), 256);
                self.0.fetch_add(1, Ordering::Relaxed);
                for (j, dst) in out.iter_mut().enumerate() {
                    let sum: i32 = rows
                        .iter()
                        .map(|(x, t)| i32::from(x[j]) * i32::from(*t))
                        .sum();
                    *dst = round.to_i8(sum as f32 / 256.);
                }
                true
            }
        }
        let check = |op: Op, bank: &[u8], bytes, round| {
            let backend = Mixer(AtomicUsize::new(0));
            let mut actual: Vec<i8> = (0..bytes).map(|i| (i * 99 + 31) as i8).collect();
            let mut expected = actual.clone();
            op.execute(bank, round, &mut expected).unwrap();
            op.execute_with(bank, round, &mut actual, &backend, &Threads)
                .unwrap();
            assert_eq!(actual, expected);
            backend.0.into_inner()
        };
        // All 65,536 signed factor/sample pairs. Odd multipliers permute the bytes.
        let n = 256 * 256;
        let bank: Vec<u8> = (0..=255).collect();
        for scale in [0.5, 1. / 64., 1. / 32768., 0.03] {
            let op = Op::Tensor(TensorOp::Broadcast {
                left: span(0, n),
                right: Operand::Constant(span(0, 256)),
                dst: span(n, n),
                shape: [1, 1, 1, 256, 256],
                lhs: [0, 0, 0, 256, 1],
                rhs: [0, 0, 0, 1, 0],
                kind: Binary::Mul,
                wide: false,
                scale,
            });
            let rows = if scale == 0.03 { 0 } else { 256 };
            assert_eq!(check(op.clone(), &bank, 2 * n, Rounding::HalfEven), rows);
            assert_eq!(check(op, &bank, 2 * n, Rounding::HalfUp), 0);
        }
        // Include clamped edge pixels, exact quarter steps and fractional
        // coordinates whose corrected Q14 coefficients cannot be narrowed.
        for (h, w) in [(8, 12), (4, 6), (2, 3), (7, 11)] {
            let (src, dst) = (4 * 6 * 17, h * w * 17);
            let op = Op::Tensor(TensorOp::Bilinear {
                src: span(0, src),
                dst: span(src, dst),
                hwc: [4, 6, 17],
                output: [h as u32, w as u32],
            });
            let calls = check(op, &[], src + dst, Rounding::HalfEven);
            if h == 7 {
                assert!((1..h * w).contains(&calls));
            } else {
                assert_eq!(calls, h * w);
            }
        }
        let (src, dst) = (3 * 5 * 16, 24 * 40 * 16);
        let op = Op::Tensor(TensorOp::Bilinear {
            src: span(0, src),
            dst: span(src, dst),
            hwc: [3, 5, 16],
            output: [24, 40],
        });
        // With one clamped axis, Q6 remains exact. Every interior product
        // has an odd numerator in Q8 and must never be truncated to Q6.
        assert_eq!(
            check(op.clone(), &[], src + dst, Rounding::HalfEven),
            24 * 40
        );
        assert_eq!(check(op, &[], src + dst, Rounding::HalfUp), 16 * 32);
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn rotary_preserves_table_phase_and_rounding_across_bands() {
        use crate::qgraph::{transformer::TransformerOp, wide::shifted};
        let (width, rows) = (10, 5);
        let n = 3 * width * rows;
        let table: Vec<i16> = (0..width * rows)
            .map(|i| (i * 8191 + 32768) as i16)
            .collect();
        let bank: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut arena: Vec<i8> = (0..2 * n).map(|i| (i * 47 + 128) as i8).collect();
        let half = width / 2;
        for shift in [-32, 0, 1, 14, 15, 31, 32, 65] {
            for rounding in [Rounding::HalfEven, Rounding::HalfUp] {
                let op = Op::Transformer(TransformerOp::Rotary {
                    src: span(0, n),
                    dst: span(n, n),
                    cos: span(0, width * rows),
                    sin: span(width * rows, width * rows),
                    width: width as u32,
                    shift,
                });
                op.execute_with(&bank, rounding, &mut arena, &Portable, &Threads)
                    .unwrap();
                for (i, row) in arena[..n].chunks_exact(width).enumerate() {
                    for j in 0..half {
                        let pos = i % rows * half + j;
                        let (c, s) = (i64::from(table[pos]), i64::from(table[pos + rows * half]));
                        let (a, b) = (i64::from(row[j]), i64::from(row[j + half]));
                        for (k, v) in [(j, a * c - b * s), (j + half, a * s + b * c)] {
                            let expected = shifted(v, shift, rounding).clamp(-128, 127) as i8;
                            assert_eq!(arena[n + i * width + k], expected);
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn rotated_key_blocks_restart_at_each_head_and_keep_tail_rows() {
        use crate::qgraph::transformer::TransformerOp;
        for tokens in [1, 15, 16, 17, 64, 65, 79] {
            let size = 64 * tokens;
            let n = 3 * size;
            let bank = (0..2 * size)
                .map(|i| (i * 37 + i / 7) as u8)
                .collect::<Vec<_>>();
            let src = span(0, n);
            let dst = span(n, n);
            let cos = span(0, size);
            let sin = span(size, size);
            let rotary = TransformerOp::Rotary {
                src,
                dst,
                cos,
                sin,
                width: 64,
                shift: 14,
            };
            let packed = TransformerOp::RotaryKeys {
                src,
                dst,
                cos,
                sin,
                width: 64,
                shift: 14,
            };
            let mut actual = (0..2 * n)
                .map(|i| (i * 31 + i / 9) as i8)
                .collect::<Vec<_>>();
            let mut expected = actual.clone();
            Op::Transformer(rotary)
                .execute(&bank, Rounding::HalfEven, &mut expected)
                .unwrap();
            Op::Transformer(packed)
                .execute_with(&bank, Rounding::HalfEven, &mut actual, &Portable, &Threads)
                .unwrap();
            for h in 0..3 {
                let base = n + h * size;
                for row in 0..tokens {
                    for i in 0..64 {
                        let offset = if row / 16 < tokens / 16 {
                            (row / 16 * 64 + i) * 16 + row % 16
                        } else {
                            row * 64 + i
                        };
                        assert_eq!(actual[base + offset], expected[base + row * 64 + i]);
                    }
                }
            }
        }
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn layer_norm_preserves_signed_extremes_and_constant_rows() {
        use crate::qgraph::{
            BlockKernel,
            transformer::{ScaledNorm, TransformerOp},
        };
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct Check(AtomicUsize);
        impl BlockKernel for Check {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                false
            }
            fn uses_scaled_norm(&self) -> bool {
                true
            }
            fn normalize_scaled(
                &self,
                _: &[i8],
                affine: &ScaledNorm<'_>,
                _: &mut [i8],
                _: [f32; 2],
            ) -> bool {
                assert_eq!(
                    affine.pairs(),
                    &[[3., 0.5], [3., 1.5], [3., -1.5], [3., -0.5]]
                );
                self.0.fetch_add(1, Ordering::Relaxed);
                // Decline the row to exercise the portable fallback too.
                false
            }
        }
        for wide in [false, true] {
            let encode = |v: i16| {
                if wide {
                    v.to_le_bytes().to_vec()
                } else {
                    vec![v as u8]
                }
            };
            let (min, max) = if wide {
                (i16::MIN, i16::MAX)
            } else {
                (-128, 127)
            };
            let bank: Vec<u8> = [3, 3, 3, 3, 1, 3, -3, -1]
                .into_iter()
                .flat_map(encode)
                .collect();
            let mut data: Vec<u8> = [min, max, max, min, min, min, min, min, max, min, min, max]
                .into_iter()
                .flat_map(encode)
                .collect();
            let pitch = data.len() / 3;
            data = data.repeat(3);
            let n = data.len();
            data.resize(2 * n, 0);
            let check = Check(AtomicUsize::new(0));
            let op = Op::Transformer(TransformerOp::LayerNorm {
                src: span(0, n),
                dst: span(n, n),
                gain: span(0, pitch),
                bias: span(pitch, pitch),
                wide,
                input_scale: 1.0,
                gain_scale: 1.0,
                bias_scale: 0.5,
                epsilon: 0.0,
            });
            op.execute_with(
                &bank,
                Rounding::HalfEven,
                bytemuck::cast_slice_mut(&mut data),
                &check,
                &Threads,
            )
            .unwrap();
            // Both signed extrema normalize to +/-1. A zero variance and zero
            // epsilon produce NaN, which saturating float-to-integer maps to 0.
            let expected: Vec<u8> = [-2, 4, 2, -4, 0, 0, 0, 0, 4, -2, -4, 2]
                .into_iter()
                .flat_map(encode)
                .collect();
            assert_eq!(&data[n..], expected.repeat(3));
            assert_eq!(check.0.load(Ordering::Relaxed), 9);
            op.execute_with(
                &bank,
                Rounding::HalfUp,
                bytemuck::cast_slice_mut(&mut data),
                &check,
                &Threads,
            )
            .unwrap();
            assert_eq!(check.0.load(Ordering::Relaxed), 9);
        }
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn deformable_sampling_splits_inside_a_query() {
        use crate::qgraph::detector::DetectorOp;
        // Three queries with three heads each. The split after four rows
        // must preserve both the selected head and the location offset.
        let mut data: Vec<u8> = (1..=24).collect();
        let mut expected = vec![];
        let mut scores = vec![];
        for row in 0..9 {
            let (x, pos) = if row % 2 == 0 { (1i16, 1) } else { (3, 2) };
            for coordinate in [2, 2, x, 2, 2, 2] {
                data.extend(coordinate.to_le_bytes());
            }
            for probability in [1.0f32, 2.0, 0.0] {
                scores.extend(probability.to_le_bytes());
            }
            for c in 0..2 {
                let lane = row % 3 * 2 + c;
                let value = i16::from(data[lane]) + 2 * i16::from(data[pos * 6 + lane]);
                expected.extend(value.to_le_bytes());
            }
        }
        data.extend(scores);
        let n = data.len();
        data.resize(n + expected.len(), 0);
        let op = Op::Detector(DetectorOp::Deformable {
            values: span(0, 24),
            locations: span(24, 108),
            probs: span(132, 108),
            dst: span(n, expected.len()),
            levels: [[1, 1], [1, 2], [1, 1]],
            points: [1, 1, 1],
            heads: 3,
            width: 2,
            scales: [1., 0.25, 1.],
        });
        op.execute_with(
            &[],
            Rounding::HalfEven,
            bytemuck::cast_slice_mut(&mut data),
            &Portable,
            &Threads,
        )
        .unwrap();
        assert_eq!(&data[n..], expected);
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn deformable_sampling_zero_pads_each_neighbor_before_weighting() {
        use crate::qgraph::detector::DetectorOp;
        // Two full blocks and a two-channel tail. A coordinate of 0 or 8 lands
        // half a pixel outside the first level. Later levels are nonzero.
        let mut data = vec![];
        for pixel in [-80i8, 40, 120, -40, 100, 100] {
            for i in -1..8 {
                data.extend([(pixel + i) as u8, (-pixel - i) as u8]);
            }
        }
        let locations = data.len();
        // (x, y, interpolated value at offset 0, fraction inside the image)
        let cases = [
            (4i16, 4i16, 10f32, 1.),
            (0, 4, 10., 0.5),
            (4, 0, -10., 0.5),
            (8, 4, 0., 0.5),
            (4, 8, 20., 0.5),
            (0, 0, -20., 0.25),
            (8, 8, -10., 0.25),
            (-2, 4, 0., 0.),
            (10, 4, 0., 0.),
            (3, 5, 47.5, 1.),
        ];
        let mut expected = vec![];
        for (x, y, base, coverage) in cases {
            data.extend(x.to_le_bytes());
            data.extend(y.to_le_bytes());
            for i in -1..8 {
                let value = (base + i as f32 * coverage).round_ties_even() as i16;
                expected.extend(value.to_le_bytes());
                expected.extend((-value).to_le_bytes());
            }
        }
        let probs = data.len();
        for _ in cases {
            data.extend(1f32.to_le_bytes());
        }
        let n = data.len();
        let size = expected.len();
        data.resize(n + size, 0);
        Op::Detector(DetectorOp::Deformable {
            values: span(0, locations),
            locations: span(locations, probs - locations),
            probs: span(probs, n - probs),
            dst: span(n, size),
            levels: [[2, 2], [1, 1], [1, 1]],
            points: [1, 0, 0],
            heads: 1,
            width: 18,
            scales: [1., 0.125, 1.],
        })
        .execute_with(
            &[],
            Rounding::HalfEven,
            bytemuck::cast_slice_mut(&mut data),
            &Portable,
            &Threads,
        )
        .unwrap();
        assert_eq!(&data[n..], expected);
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn gated_norm_resets_scratch_and_keeps_the_absolute_input_row() {
        use crate::qgraph::detector::DetectorOp;
        // Two gains and two offsets, then a gate rising from 0.5 to 1
        // between 0 and 4. Negative inputs take the complement.
        let mut bank = [0u32; 4];
        let raw: &mut [u8] = bytemuck::cast_slice_mut(&mut bank);
        raw[..4].copy_from_slice(&[2, 0, 3, 0]);
        raw[8..12].copy_from_slice(&0.5f32.to_le_bytes());
        raw[12..].copy_from_slice(&1f32.to_le_bytes());
        // Row 0 mixes to [5.5, 6.75]. Ignoring the remainders would
        // reverse that ordering. Row 1 exercises both saturated ends.
        let a = [8i16, 9, 10, 12, 0, 8];
        let b = [4, 0, 0, 5, 0, 0];
        let gates = [1, 2, -3, 0, i16::MAX, i16::MIN, 0, 5, 0, 0, 0, 0];
        let mut data: Vec<u8> = a
            .into_iter()
            .chain(b)
            .chain(gates)
            .flat_map(i16::to_le_bytes)
            .collect();
        data.resize(60, 0);
        let op = Op::Detector(DetectorOp::GatedNorm {
            a: span(0, 12),
            b: span(12, 12),
            gate: span(24, 24),
            dst: span(48, 12),
            gamma: span(0, 4),
            beta: span(4, 4),
            sigmoid: span(8, 8),
            shift: 2,
            scales: [1.; 5],
            epsilon: 0.,
        });
        op.execute_with(
            raw,
            Rounding::HalfEven,
            bytemuck::cast_slice_mut(&mut data),
            &Portable,
            &Threads,
        )
        .unwrap();
        let expected: Vec<u8> = [-2i16, 3, 2, -3, -2, 3]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        assert_eq!(&data[48..], expected);
    }

    #[cfg(feature = "espdl-transformer")]
    #[test]
    fn attention_splits_inside_a_head_and_preserves_the_last_key_tile() {
        use crate::qgraph::{BlockKernel, attention::Attention};
        use core::sync::atomic::{AtomicUsize, Ordering};
        #[derive(Default)]
        struct Dots {
            score_tiles: AtomicUsize,
            wide_rows: AtomicUsize,
            projections: AtomicUsize,
            panel_rows: AtomicUsize,
            group_rows: AtomicUsize,
            probes: AtomicUsize,
            skipped: AtomicUsize,
            decline_panels: bool,
            decline_tail: bool,
        }
        impl Dots {
            fn panel(&self, p: &mut crate::qgraph::attention::BytePanels<'_>, i: usize) {
                let k = &p.keys[i];
                assert!(self.attention_project(p.query, k, 1024, p.dots, false));
                let (peak, sum) = self
                    .attention_scores(p.dots, p.peak(), p.shift, p.scores, p.factors)
                    .unwrap();
                p.advance(self, peak, sum);
                if sum != 0 {
                    assert!(self.attention_project(
                        p.factors,
                        &p.values[i * 1024..],
                        p.values.len() / 4,
                        p.acc,
                        true
                    ));
                }
            }
        }
        impl BlockKernel for Dots {
            fn accumulate(&self, sums: &mut [i32; 16], x: &[i8], weights: &[i8]) -> bool {
                assert_eq!(x.len() * 16, weights.len());
                if !x.len().is_multiple_of(16) {
                    return false;
                }
                for (&e, row) in x.iter().zip(weights.chunks_exact(16)) {
                    for (sum, &v) in sums.iter_mut().zip(row) {
                        *sum += i32::from(e) * i32::from(v);
                    }
                }
                true
            }
            fn wide_dot(&self, a: &[u8], b: &[u8], widths: [usize; 2]) -> Option<i64> {
                assert!(matches!(widths, [1, 1] | [2, 2]));
                let v = |x: &[u8]| {
                    if x.len() == 1 {
                        i64::from(x[0] as i8)
                    } else {
                        i64::from(i16::from_le_bytes([x[0], x[1]]))
                    }
                };
                Some(
                    a.chunks_exact(widths[0])
                        .zip(b.chunks_exact(widths[1]))
                        .map(|(x, y)| v(x) * v(y))
                        .sum(),
                )
            }
            fn attention_dots(&self, q: &[i8], keys: &[i8], wide: bool, dots: &mut [i32]) -> bool {
                let bytes = 1 + usize::from(wide);
                let width = q.len() / bytes;
                assert_eq!(keys.len(), dots.len() * q.len());
                if width != 24 && !(width == 64 && !wide) {
                    return false;
                }
                for (dot, key) in dots.iter_mut().zip(keys.chunks_exact(q.len())) {
                    let sum = self
                        .wide_dot(
                            bytemuck::cast_slice(q),
                            bytemuck::cast_slice(key),
                            [bytes; 2],
                        )
                        .unwrap();
                    *dot = if wide {
                        libm::rint(sum as f64 / 32.0) as i32
                    } else {
                        sum as i32
                    };
                }
                true
            }
            fn attention_scores16(
                &self,
                q: &[i8],
                keys: &[i8],
                scores: &mut [i32],
                scale: f32,
                mut peak: f32,
            ) -> Option<f32> {
                // Mix a fused full tile with the two-step tail in one row.
                if scores.len() != 64 || !self.attention_dots(q, keys, true, scores) {
                    return None;
                }
                for dot in scores {
                    let logit = *dot as f32 * scale;
                    *dot = logit.to_bits() as i32;
                    peak = peak.max(logit);
                }
                Some(peak)
            }
            fn attention_panels(&self, p: &mut crate::qgraph::attention::BytePanels<'_>) -> bool {
                self.panel_rows.fetch_add(1, Ordering::Relaxed);
                if self.decline_panels {
                    p.dots.fill(i32::MAX);
                    p.factors.fill(-128);
                    return false;
                }
                for i in 0..p.keys.len() {
                    self.panel(p, i);
                }
                true
            }
            fn attention_group(&self, g: &mut crate::qgraph::attention::ByteGroup<'_>) -> bool {
                self.group_rows
                    .fetch_add(g.queries.len(), Ordering::Relaxed);
                if self.decline_panels {
                    g.acc.fill([i32::MAX; 64]);
                    g.dots.fill(i32::MAX);
                    g.factors.fill(-128);
                    return false;
                }
                let mut skipped = 0;
                for i in 0..g.keys.len() {
                    let bounds = g.bounds.get(i.wrapping_sub(1));
                    g.for_each(|row| {
                        if let Some(b) = bounds {
                            self.probes.fetch_add(1, Ordering::Relaxed);
                            let upper: i32 = row
                                .query
                                .iter()
                                .enumerate()
                                .map(|(d, &q)| {
                                    i32::from(q) * i32::from(b[d + 64 * usize::from(q < 0)])
                                })
                                .sum();
                            let boundary = row.peak() - row.zero_distance as i32;
                            assert!(!row.excludes(row.peak() + 1));
                            assert!(!row.excludes(boundary + 1));
                            assert!(row.excludes(boundary));
                            if row.excludes(upper) {
                                row.advance(self, row.peak(), 0);
                                skipped += 1;
                                return;
                            }
                        }
                        self.panel(row, i);
                    });
                }
                g.skipped = skipped;
                self.skipped.fetch_add(skipped, Ordering::Relaxed);
                true
            }

            fn attention_bounds(&self, keys: &[[i8; 4096]], bounds: &mut [[i8; 128]]) -> bool {
                // Both test panels have a constant key. These writes alias the
                // last few unused output rows, which must be recomputed later.
                assert_eq!(keys.len(), 1);
                assert!(keys[0].iter().all(|&v| v == keys[0][0]));
                bounds[0].fill(keys[0][0]);
                true
            }

            fn attention_project(
                &self,
                x: &[i8],
                weights: &[i8],
                stride: usize,
                sums: &mut [i32],
                add: bool,
            ) -> bool {
                if add && x.len() == 1 && sums.len() == 64 {
                    if self.decline_tail {
                        return false;
                    }
                    for (i, group) in sums.chunks_exact_mut(16).enumerate() {
                        for (sum, &v) in group.iter_mut().zip(&weights[i * stride..]) {
                            *sum += i32::from(x[0]) * i32::from(v);
                        }
                    }
                    return true;
                }
                if x.len() != 64 || sums.len() != 64 {
                    return false;
                }
                if !add {
                    assert_eq!(stride, 1024);
                    self.projections.fetch_add(1, Ordering::Relaxed);
                    sums.fill(0);
                }
                for (i, group) in sums.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    assert!(self.accumulate(group, x, &weights[i * stride..][..1024]));
                }
                true
            }
            fn attention_scores(
                &self,
                dots: &[i32],
                previous: i32,
                shift: u8,
                scores: &[u32; 256],
                factors: &mut [i8],
            ) -> Option<(i32, u32)> {
                assert_eq!(dots.len(), factors.len());
                if dots.len() != 64 {
                    return None;
                }
                self.score_tiles.fetch_add(1, Ordering::Relaxed);
                let next = dots.iter().copied().fold(previous, i32::max);
                let mut sum = 0;
                for (&dot, out) in dots.iter().zip(factors) {
                    let score = scores[((next - dot) >> shift).min(255) as usize];
                    *out = score as i8;
                    sum += score;
                }
                Some((next, sum))
            }
            fn weighted_sum(&self, acc: &mut [i32], f: &[i8], values: &[i8]) -> bool {
                assert!(f.iter().all(|e| *e >= 0));
                assert!(f.iter().any(|e| *e != 0));
                if f.len() != 64 {
                    return false;
                }
                for (&e, row) in f.iter().zip(values.chunks_exact(acc.len())) {
                    for (a, &x) in acc.iter_mut().zip(row) {
                        *a += i32::from(x) * i32::from(e);
                    }
                }
                true
            }
            fn weighted_sum16(&self, acc: &mut [i64], f: &[u32], values: &[i8]) -> bool {
                assert!(f.len().is_multiple_of(4));
                self.wide_rows.fetch_add(f.len(), Ordering::Relaxed);
                assert_eq!(values.len(), 2 * acc.len() * f.len());
                assert_eq!(acc.as_ptr() as usize % 16, 0);
                assert_eq!(f.as_ptr() as usize % 16, 0);
                // Each call produces a new subtotal, even on a reused tile.
                acc.fill(0);
                for (&weight, row) in f.iter().zip(values.chunks_exact(acc.len() * 2)) {
                    assert!(weight < 1 << 30);
                    let low = i64::from(weight as i16);
                    let high = i64::from((weight >> 16) as i16) + i64::from(low < 0);
                    assert_eq!(low + (high << 16), i64::from(weight));
                    for (a, x) in acc.iter_mut().zip(row.chunks_exact(2)) {
                        let x = i64::from(i16::from_le_bytes([x[0] as u8, x[1] as u8]));
                        *a += low * x + ((high * x) << 16);
                    }
                }
                true
            }
            fn weighted_blocks16(
                &self,
                acc: &mut [i64],
                f: &[u32],
                values: &[i8],
                block_bytes: usize,
            ) -> bool {
                assert!(block_bytes >= f.len() * 16);
                for (i, channels) in acc.chunks_exact_mut(8).enumerate() {
                    let rows = &values[i * block_bytes..][..f.len() * 16];
                    assert!(self.weighted_sum16(channels, f, rows));
                }
                true
            }
        }
        let mut params = vec![0f32; 2048 + 128];
        for (i, x) in params[..2048].iter_mut().enumerate() {
            *x = libm::expf(-(i as f32) / 64.);
        }
        let bank = bytemuck::cast_slice_mut::<_, u8>(&mut params);
        for (wide, width, peak, count) in [
            (false, 64, 127u8, None),
            (false, 64, 127, Some(128)),
            (false, 64, 127, Some(130)),
            (false, 64, 126, None),
            (false, 64, 125, None),
            (false, 64, 124, None),
            (false, 24, 127, None),
            (false, 16, 127, None),
            (false, 32, 255, None),
            (false, 32, 126, None),
            (true, 24, 127, None),
            (true, 16, 127, None),
            (true, 12, 127, None),
        ] {
            for (i, x) in bank[8192..].iter_mut().enumerate() {
                *x = peak.saturating_sub((i / 2) as u8);
            }
            if peak == 126 {
                // Signed factors alone do not prove a constant LUT tail.
                bank[8192 + 400] = 1;
            }
            // Exercise two complete tiles and both vector and scalar tails.
            let blank_tile = !wide && (width == 16 || peak == 125);
            let tokens = count.unwrap_or(if blank_tile || width == 64 {
                129
            } else if wide && width == 24 {
                141
            } else {
                65
            });
            let n = tokens * 3 * width * (1 + usize::from(wide));
            let op = Op::Attention(Attention {
                qkv: [span(0, n), span(n, n), span(2 * n, n)],
                dst: span(3 * n, n),
                heads: 3,
                width: width as u32,
                wide,
                exp_table: span(0, 8192),
                score_table: span(8192, 512),
                index_shift: if blank_tile || peak == 124 { 0 } else { 10 },
                logit_scale: if wide { 1e-9 } else { 1e-5 },
                value_scale: 0.25,
                output_scale: 2.,
            });
            let mut actual: Vec<i8> = (0..n * 4).map(|i| (i * 13 + i / 17) as i8).collect();
            if peak == 124 {
                // The upper bound always ties the existing peak. The
                // sampling rule should disable further probes.
                actual[..2 * n].fill(1);
            }
            if blank_tile {
                // Give the middle tile a much lower score than the running
                // peak. Its values must not affect the final partial tile.
                actual[..2 * n].fill(1);
                actual[2 * n..3 * n].fill(6);
                for head in 0..3 {
                    let start = (head * tokens + 64) * width;
                    actual[n + start..][..64 * width].fill(-128);
                    actual[2 * n + start..][..64 * width].fill(127);
                }
            }
            let mut expected = actual.clone();
            op.execute(bank, Rounding::HalfEven, &mut expected).unwrap();
            let dots = Dots::default();
            op.execute_with(bank, Rounding::HalfEven, &mut actual, &dots, &Threads)
                .unwrap();
            assert_eq!(actual, expected);
            if blank_tile {
                assert!(actual[3 * n..].iter().all(|&x| x == 3));
            }
            let tiles = if !wide && matches!(peak, 124 | 125 | 127) {
                tokens * 3 * (tokens / 64)
            } else {
                0
            };
            assert_eq!(dots.score_tiles.load(Ordering::Relaxed), tiles);
            if wide {
                // The 141-key case sends 64 + 64 + 12 rows per query.
                assert_eq!(
                    dots.wide_rows.load(Ordering::Relaxed),
                    3 * tokens * (tokens / 4 * 4)
                );
            }
            let Op::Attention(params) = op else {
                unreachable!()
            };
            let blocked = Op::BlockedAttention(params);
            let pitch = width * (1 + usize::from(wide));
            if !pitch.is_multiple_of(16) {
                assert!(
                    blocked
                        .execute(bank, Rounding::HalfEven, &mut actual)
                        .is_err()
                );
                continue;
            }
            for h in 0..3 {
                let base = 2 * n + h * pitch * tokens;
                for t in 0..tokens {
                    for i in 0..pitch {
                        actual[base + (i / 16 * tokens + t) * 16 + i % 16] =
                            expected[base + t * pitch + i];
                    }
                }
            }
            actual[3 * n..].fill(-128);
            if wide {
                blocked
                    .execute(bank, Rounding::HalfEven, &mut actual)
                    .unwrap();
                assert_eq!(actual[3 * n..], expected[3 * n..]);
                actual[3 * n..].fill(-128);
                dots.wide_rows.store(0, Ordering::Relaxed);
            }
            blocked
                .execute_with(bank, Rounding::HalfEven, &mut actual, &dots, &Threads)
                .unwrap();
            assert_eq!(actual[3 * n..], expected[3 * n..]);
            if wide {
                assert_eq!(
                    dots.wide_rows.load(Ordering::Relaxed),
                    3 * tokens * (tokens / 4 * 4) * (width / 8)
                );
                assert!(
                    Op::BlockedKeyValueAttention(params)
                        .execute(bank, Rounding::HalfEven, &mut actual)
                        .is_err()
                );
                continue;
            }
            for h in 0..3 {
                let base = n + h * width * tokens;
                for t in 0..(tokens / 16 * 16) {
                    for i in 0..width {
                        actual[base + (t / 16 * width + i) * 16 + t % 16] =
                            expected[base + t * width + i];
                    }
                }
            }
            let both = Op::BlockedKeyValueAttention(params);
            dots.score_tiles.store(0, Ordering::Relaxed);
            actual[3 * n..].fill(-128);
            both.execute_with(bank, Rounding::HalfEven, &mut actual, &dots, &Threads)
                .unwrap();
            assert_eq!(actual[3 * n..], expected[3 * n..]);
            let skipped = dots.skipped.load(Ordering::Relaxed);
            let probes = dots.probes.load(Ordering::Relaxed);
            match peak {
                125 => {
                    assert!(skipped > 3 * tokens - 24);
                    assert_eq!(probes, skipped);
                }
                124 => {
                    assert_eq!(skipped, 0);
                    assert!((16..=4 * 16).contains(&probes));
                }
                _ => assert_eq!(probes, 0),
            }
            assert_eq!(dots.score_tiles.load(Ordering::Relaxed) + skipped, tiles);
            if width == 64 {
                let panels = tokens * 3 * (tokens / 64);
                assert_eq!(dots.projections.load(Ordering::Relaxed) + skipped, panels);
                // A nonconstant LUT tail must stay on the 512-entry path.
                let rows = if peak == 126 { 0 } else { 3 * tokens };
                let grouped = dots.group_rows.load(Ordering::Relaxed);
                if rows > 0 && tokens % 64 <= 1 {
                    // Two worker bands can split a head, leaving up to three
                    // ungrouped rows per fragment.
                    assert!(grouped.is_multiple_of(4) && grouped >= rows - 12);
                } else {
                    assert_eq!(grouped, 0);
                }
                assert_eq!(dots.panel_rows.load(Ordering::Relaxed) + grouped, rows);
                if peak == 127 && tokens == 129 {
                    // A rejection even during the class-token projection
                    // retries the remaining queries from their original Qs.
                    let fallback = Dots {
                        decline_tail: true,
                        ..Default::default()
                    };
                    actual[3 * n..].fill(-128);
                    both.execute_with(bank, Rounding::HalfEven, &mut actual, &fallback, &Threads)
                        .unwrap();
                    assert!(fallback.group_rows.load(Ordering::Relaxed) > 0);
                    assert_eq!(fallback.panel_rows.load(Ordering::Relaxed), rows);
                    assert_eq!(actual[3 * n..], expected[3 * n..]);
                }
                // Declining after touching scratch must leave a full replay possible.
                if peak == 127 {
                    let fallback = Dots {
                        decline_panels: true,
                        ..Default::default()
                    };
                    actual[3 * n..].fill(-128);
                    both.execute_with(bank, Rounding::HalfEven, &mut actual, &fallback, &Threads)
                        .unwrap();
                    assert_eq!(actual[3 * n..], expected[3 * n..]);
                    assert_eq!(fallback.score_tiles.load(Ordering::Relaxed), panels);
                }
            }
            actual[3 * n..].fill(-128);
            both.execute(bank, Rounding::HalfEven, &mut actual).unwrap();
            assert_eq!(actual[3 * n..], expected[3 * n..]);
        }
    }
}
