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
/// A work row can be one pixel when a convolution splits across columns.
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
    impl RowExecutor<Portable> for Threads {
        fn run<F>(&self, k: &Portable, out: &mut [i8], work: RowWork, job: F) -> Result<(), Error>
        where
            F: Fn(&Portable, usize, &mut [i8]) -> Result<(), Error> + Sync,
        {
            let (row, split) = work.midpoint(out.len(), 0).expect("two complete bands");
            let (head, tail) = out.split_at_mut(split);
            thread::scope(|s| {
                let remote = s.spawn(|| job(k, row, tail));
                job(k, 0, head).and(remote.join().unwrap())
            })
        }
    }
    fn span(start: usize, len: usize) -> Span {
        Span {
            start: start as u32,
            len: len as u32,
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
}
