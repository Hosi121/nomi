//! FP32 batch-one NCTHW kernels for the video stem and depthwise blocks.
use crate::{Error, conv::Schedule};

const POOL_TILE: usize = 64;

pub(crate) fn size(dims: &[usize]) -> Result<usize, Error> {
    if dims.contains(&0) {
        return Err(Error::InvalidShape);
    }
    dims.iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b).ok_or(Error::SizeOverflow))
}

pub(crate) fn pooled([t, h, w]: [usize; 3]) -> [usize; 3] {
    [t, h, w].map(|v| v.div_ceil(2))
}

pub(crate) struct Depthwise<'a> {
    pub cthw: [usize; 4],
    pub weights: &'a [f32],
    pub bias: &'a [f32],
    pub stride: usize,
    pub silu: bool,
}

impl Depthwise<'_> {
    pub fn run(
        &self,
        input: &[f32],
        output: &mut [f32],
        schedule: &mut Schedule,
    ) -> Result<(), Error> {
        let [channels, time, height, width] = self.cthw;
        if !matches!(self.stride, 1 | 2) {
            return Err(Error::InvalidShape);
        }
        let ot = time.div_ceil(self.stride);
        let oh = height.div_ceil(self.stride);
        let ow = width.div_ceil(self.stride);
        if input.len() != size(&self.cthw)?
            || output.len() != size(&[channels, ot, oh, ow])?
            || self.weights.len() != size(&[channels, 27])?
            || self.bias.len() != channels
        {
            return Err(Error::Length);
        }
        let spatial = super::Conv2d::new(
            crate::Image {
                channels: 1,
                height,
                width,
            },
            1,
            [3; 2],
            [self.stride; 2],
            [1; 2],
            1,
        )?;
        let plane = height * width;
        schedule.executor.for_each(
            output,
            oh * ow,
            (oh * ow).saturating_mul(27),
            schedule.checkpoint,
            &|index, dst| {
                let channel = index / ot;
                let center = index % ot * self.stride;
                dst.fill(self.bias[channel]);
                for it in center.saturating_sub(1)..=center.saturating_add(1).min(time - 1) {
                    let tap = (it + 1 - center) * 9;
                    let first = (channel * time + it) * plane;
                    let weights = &self.weights[channel * 27 + tap..][..9];
                    super::accumulate_spatial_plane(
                        spatial,
                        weights,
                        &input[first..][..plane],
                        0,
                        dst,
                        0,
                    );
                }
                if self.silu {
                    for v in dst {
                        *v = crate::silu(*v);
                    }
                }
            },
        );
        Ok(())
    }
}

// Accumulate up to three vertical taps before writing back. The const row
// count lets the compiler keep one 3×3 temporal slice of weights in registers.
fn add_patch<const ROWS: usize>(out: &mut [f32], x0: usize, rows: [&[f32]; ROWS], weights: &[f32]) {
    let w = rows[0].len();
    let (kernel, _) = weights.as_chunks::<3>();
    // Copy the taps before the pixel loop so each block can reuse the same registers.
    let kernel = *<&[[f32; 3]; ROWS]>::try_from(kernel).unwrap();
    if x0 == 0 {
        for (row, k) in rows.iter().zip(&kernel) {
            out[0] += row[0] * k[1];
            if w > 1 {
                out[0] += row[1] * k[2];
            }
        }
    }
    let first = usize::from(x0 == 0);
    let last = (w / 2).saturating_sub(x0).min(out.len());
    if first < last {
        let mut col = 2 * (x0 + first) - 1;
        // Consecutive stride-two outputs share one input sample per row.
        let (blocks, tail) = out[first..last].as_chunks_mut::<4>();
        for block in blocks {
            let mut sums = *block;
            for (row, k) in rows.iter().zip(&kernel) {
                let patch = &row[col..col + 9];
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum += patch[2 * i] * k[0];
                    *sum += patch[2 * i + 1] * k[1];
                    *sum += patch[2 * i + 2] * k[2];
                }
            }
            *block = sums;
            col += 8;
        }
        for dst in tail {
            let mut sum = *dst;
            for (row, k) in rows.iter().zip(&kernel) {
                let patch = &row[col..col + 3];
                sum += patch[0] * k[0];
                sum += patch[1] * k[1];
                sum += patch[2] * k[2];
            }
            *dst = sum;
            col += 2;
        }
    }
    if w > 1 && w % 2 == 1 && x0 + out.len() == w.div_ceil(2) {
        let dst = out.last_mut().unwrap();
        for (row, k) in rows.iter().zip(&kernel) {
            *dst += row[w - 2] * k[0];
            *dst += row[w - 1] * k[1];
        }
    }
}

struct Filter<'a> {
    input: &'a [f32],
    thw: [usize; 3],
    channel_stride: usize,
    ring: bool,
    weights: &'a [f32],
    bias: f32,
}

impl Filter<'_> {
    fn row(&self, time: usize, y: usize, x0: usize, out: &mut [f32]) {
        let [t, h, w] = self.thw;
        out.fill(self.bias);
        let center = y * 2;
        for (channel, taps) in self
            .input
            .chunks_exact(self.channel_stride)
            .zip(self.weights.chunks_exact(27))
        {
            for f in time.saturating_sub(1)..(time + 2).min(t) {
                let slot = if self.ring { f % 3 } else { f };
                let frame = &channel[slot * h * w..(slot + 1) * h * w];
                let lo = center.saturating_sub(1);
                let hi = (center + 2).min(h);
                let k = (f + 1 - time) * 9 + (lo + 1 - center) * 3;
                let a = &frame[lo * w..(lo + 1) * w];
                match hi - lo {
                    1 => add_patch(out, x0, [a], &taps[k..k + 3]),
                    2 => add_patch(out, x0, [a, &frame[(lo + 1) * w..hi * w]], &taps[k..k + 6]),
                    _ => add_patch(
                        out,
                        x0,
                        [
                            a,
                            &frame[(lo + 1) * w..(lo + 2) * w],
                            &frame[(lo + 2) * w..hi * w],
                        ],
                        &taps[k..k + 9],
                    ),
                }
            }
        }
    }
    fn pool_frame(&self, time: usize, out: &mut [f32], frames: core::ops::Range<usize>) {
        let [t, h, w] = self.thw;
        let (ch, cw) = (h.div_ceil(2), w.div_ceil(2));
        let [_, ph, pw] = pooled([t, ch, cw]);
        // Private to the executing core, independent of image width. Carry the
        // final convolution sample into the next tile's overlapping left tap.
        let mut tile = [0.; 2 * POOL_TILE];
        for y in 0..ch {
            let mut left = f32::NEG_INFINITY;
            for x0 in (0..pw).step_by(POOL_TILE) {
                let used = (cw - 2 * x0).min(tile.len());
                self.row(time, y, 2 * x0, &mut tile[..used]);
                let columns = used.div_ceil(2);
                for i in 0..columns {
                    let center = tile[2 * i];
                    let right = if 2 * i + 1 < used {
                        tile[2 * i + 1]
                    } else {
                        f32::NEG_INFINITY
                    };
                    tile[i] = left.max(center).max(right);
                    left = right;
                }
                for f in frames.clone() {
                    for iy in consumers(y, ph) {
                        let start = (f * ph + iy) * pw + x0;
                        for (dst, &v) in
                            out[start..start + columns].iter_mut().zip(&tile[..columns])
                        {
                            *dst = dst.max(v);
                        }
                    }
                }
            }
        }
    }
}

// Which centers of stride-two, pad-one windows consume this coordinate?
pub(crate) fn consumers(i: usize, n: usize) -> core::ops::Range<usize> {
    i / 2..(i.div_ceil(2) + 1).min(n)
}

pub(crate) struct Stem<'a> {
    pub cthw: [usize; 4],
    pub weights: &'a [f32],
    pub bias: &'a [f32],
    pub relu: bool,
}
impl Stem<'_> {
    pub(crate) fn validate(&self, output: &[f32], pool: bool) -> Result<(), Error> {
        let [c, t, h, w] = self.cthw;
        size(&self.cthw)?;
        let mut shape = [t, h.div_ceil(2), w.div_ceil(2)];
        if pool {
            shape = pooled(shape);
        }
        let oc = self.bias.len();
        if self.weights.len() != size(&[oc, c, 27])?
            || output.len() != size(&[oc, shape[0], shape[1], shape[2]])?
        {
            return Err(Error::Length);
        }
        Ok(())
    }

    pub(crate) fn frame(
        &self,
        time: usize,
        input: &[f32],
        output: &mut [f32],
        destinations: Option<core::ops::Range<usize>>,
        schedule: &mut Schedule,
    ) {
        let [c, t, h, w] = self.cthw;
        let (ch, cw) = (h.div_ceil(2), w.div_ceil(2));
        let volume = output.len() / self.bias.len();
        // The reader stores at most three frames per channel. Share the
        // spatial loop with resident input and vary only its frame address.
        let channel_stride = input.len() / c;
        let ring = channel_stride < t * h * w;
        let cost = (ch * cw).saturating_mul(c * 27);
        schedule
            .executor
            .for_each(output, volume, cost, schedule.checkpoint, &|oc, out| {
                let filter = Filter {
                    input,
                    thw: [t, h, w],
                    channel_stride,
                    ring,
                    weights: &self.weights[oc * c * 27..(oc + 1) * c * 27],
                    bias: self.bias[oc],
                };
                if let Some(frames) = &destinations {
                    filter.pool_frame(time, out, frames.clone());
                } else {
                    let plane = &mut out[time * ch * cw..(time + 1) * ch * cw];
                    for (y, row) in plane.chunks_exact_mut(cw).enumerate() {
                        filter.row(time, y, 0, row);
                        if self.relu {
                            for v in row {
                                *v = v.max(0.);
                            }
                        }
                    }
                }
            });
    }

    // Pool and ReLU commute for a max reduction. Initializing the destination
    // to zero applies ReLU without visiting the convolution result separately.
    fn init_pool(&self, output: &mut [f32]) {
        output.fill(if self.relu { 0. } else { f32::NEG_INFINITY });
    }

    pub fn run(
        &self,
        input: &[f32],
        output: &mut [f32],
        pool: bool,
        schedule: &mut Schedule,
    ) -> Result<(), Error> {
        self.validate(output, pool)?;
        if input.len() != size(&self.cthw)? {
            return Err(Error::Length);
        }
        if pool {
            self.init_pool(output);
        }
        for time in 0..self.cthw[1] {
            self.frame(
                time,
                input,
                output,
                pool.then(|| consumers(time, self.cthw[1].div_ceil(2))),
                schedule,
            );
        }
        Ok(())
    }

    // Load the three real input planes needed for this convolution time.
    // A window cache can jump over times whose spatial outputs are available.
    pub(crate) fn read_neighbors(
        &self,
        time: usize,
        next: &mut usize,
        ring: &mut [f32],
        read: &mut impl FnMut(usize, &mut [f32]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let [_, t, h, w] = self.cthw;
        let plane = h * w;
        *next = (*next).max(time.saturating_sub(1));
        while *next < (time + 2).min(t) {
            for (channel, history) in ring.chunks_exact_mut(t.min(3) * plane).enumerate() {
                let at = (*next % 3) * plane;
                read((channel * t + *next) * plane, &mut history[at..at + plane])?;
            }
            *next += 1;
        }
        Ok(())
    }

    pub fn run_from_reader(
        &self,
        mut read: impl FnMut(usize, &mut [f32]) -> Result<(), Error>,
        output: &mut [f32],
        ring: &mut [f32],
        schedule: &mut Schedule,
    ) -> Result<(), Error> {
        let [c, t, h, w] = self.cthw;
        self.validate(output, true)?;
        let frames = t.min(3);
        if ring.len() != size(&[c, frames, h, w])? {
            return Err(Error::Length);
        }
        self.init_pool(output);
        let mut next = 0;
        for time in 0..t {
            self.read_neighbors(time, &mut next, ring, &mut read)?;
            self.frame(
                time,
                ring,
                output,
                Some(consumers(time, t.div_ceil(2))),
                schedule,
            );
        }
        Ok(())
    }
}

pub(crate) fn max_pool(
    cthw: [usize; 4],
    input: &[f32],
    out: &mut [f32],
    schedule: &mut Schedule,
) -> Result<(), Error> {
    let [c, t, h, w] = cthw;
    let [pt, ph, pw] = pooled([t, h, w]);
    if input.len() != size(&cthw)? || out.len() != size(&[c, pt, ph, pw])? {
        return Err(Error::Length);
    }
    schedule.executor.for_each(
        out,
        ph * pw,
        (ph * pw).saturating_mul(27),
        schedule.checkpoint,
        &|i, plane| {
            let f = i % pt;
            let channel = &input[(i / pt) * t * h * w..(i / pt + 1) * t * h * w];
            for (y, row) in plane.chunks_exact_mut(pw).enumerate() {
                for (x, dst) in row.iter_mut().enumerate() {
                    let mut hi = f32::NEG_INFINITY;
                    for it in (2 * f).saturating_sub(1)..(2 * f + 2).min(t) {
                        for iy in (2 * y).saturating_sub(1)..(2 * y + 2).min(h) {
                            let start = (it * h + iy) * w;
                            for &v in &channel
                                [start + (2 * x).saturating_sub(1)..start + (2 * x + 2).min(w)]
                            {
                                hi = hi.max(v);
                            }
                        }
                    }
                    *dst = hi;
                }
            }
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;

    #[test]
    fn depthwise_windows_match_ordered_ncthw_at_every_border() {
        for [t, h, w] in [[1, 1, 1], [2, 3, 2], [3, 5, 8], [4, 8, 7]] {
            for stride in [1, 2] {
                let ch = 3;
                let input: std::vec::Vec<_> = (0..ch * t * h * w)
                    .map(|i| ((i * 13 % 73) as f32 - 36.) / 7.)
                    .collect();
                let weights: std::vec::Vec<_> = (0..ch * 27)
                    .map(|i| ((i * 7 % 23) as f32 - 11.) / 9.)
                    .collect();
                let bias = [3., -0.125, 1.75];
                let layer = Depthwise {
                    cthw: [ch, t, h, w],
                    weights: &weights,
                    bias: &bias,
                    stride,
                    silu: false,
                };
                let [ot, oh, ow] = [t, h, w].map(|d| d.div_ceil(stride));
                let mut got = vec![f32::NAN; ch * ot * oh * ow];
                layer
                    .run(
                        &input,
                        &mut got,
                        &mut Schedule {
                            executor: &crate::conv::SerialPlanes,
                            checkpoint: &mut || {},
                        },
                    )
                    .unwrap();
                for (index, &v) in got.iter().enumerate() {
                    let c = index / (ot * oh * ow);
                    let center =
                        [index / (oh * ow) % ot, index / ow % oh, index % ow].map(|i| i * stride);
                    let mut sum = bias[c];
                    for (tap, &weight) in weights[c * 27..][..27].iter().enumerate() {
                        let offset = [tap / 9, tap / 3 % 3, tap % 3];
                        let [Some(it), Some(y), Some(x)] =
                            core::array::from_fn(|i| (center[i] + offset[i]).checked_sub(1))
                        else {
                            continue;
                        };
                        if it < t && y < h && x < w {
                            sum += weight * input[((c * t + it) * h + y) * w + x];
                        }
                    }
                    assert_eq!(v.to_bits(), sum.to_bits());
                }
            }
        }
    }

    #[test]
    fn streaming_reads_each_plane_once_and_matches_materialized_pooling() {
        for [t, h, w] in [
            [1, 1, 1],
            [2, 4, 3],
            [5, 7, 8],
            [6, 8, 9],
            [3, 5, 259],
            [2, 4, 260],
        ] {
            let shape = [2, t, h, w];
            let input: std::vec::Vec<_> = (0..2 * t * h * w)
                .map(|i| (i * 7 % 29) as f32 - 14.)
                .collect();
            let weights: std::vec::Vec<_> =
                (0..3 * 2 * 27).map(|i| (i * 13 % 11) as f32 - 5.).collect();
            let stem = Stem {
                cthw: shape,
                weights: &weights,
                bias: &[-7., 0., 17.],
                relu: true,
            };
            let [ch, cw] = [h, w].map(|v| v.div_ceil(2));
            let mut materialized = vec![0.; 3 * t * ch * cw];
            let mut schedule = Schedule {
                executor: &crate::conv::SerialPlanes,
                checkpoint: &mut || {},
            };
            stem.run(&input, &mut materialized, false, &mut schedule)
                .unwrap();
            // Independent scalar dot product at both borders and the tile seam.
            for ox in [0, 1, 127, 128, cw - 1].into_iter().filter(|&x| x < cw) {
                for time in 0..t {
                    for y in 0..ch {
                        let mut sum = stem.bias[0];
                        for c in 0..2 {
                            for kt in 0..3 {
                                for ky in 0..3 {
                                    for kx in 0..3 {
                                        let it = (time + kt).wrapping_sub(1);
                                        let iy = (2 * y + ky).wrapping_sub(1);
                                        let ix = (2 * ox + kx).wrapping_sub(1);
                                        if it < t && iy < h && ix < w {
                                            sum += input[((c * t + it) * h + iy) * w + ix]
                                                * weights[((c * 3 + kt) * 3 + ky) * 3 + kx];
                                        }
                                    }
                                }
                            }
                        }
                        assert_eq!(materialized[(time * ch + y) * cw + ox], sum.max(0.));
                    }
                }
            }
            let n = 3 * size(&pooled([t, ch, cw])).unwrap();
            let mut expected = vec![0.; n];
            max_pool([3, t, ch, cw], &materialized, &mut expected, &mut schedule).unwrap();
            let mut out = vec![f32::NAN; n];
            stem.run(&input, &mut out, true, &mut schedule).unwrap();
            assert_eq!(out, expected);
            let mut ring = vec![f32::NAN; 2 * t.min(3) * h * w];
            let mut reads = vec![0; 2 * t];
            let mut read = |offset: usize, buf: &mut [f32]| {
                assert_eq!(buf.len(), h * w);
                assert_eq!(offset % (h * w), 0);
                reads[offset / (h * w)] += 1;
                buf.copy_from_slice(&input[offset..offset + buf.len()]);
                Ok(())
            };
            out.fill(f32::NAN);
            stem.run_from_reader(&mut read, &mut out, &mut ring, &mut schedule)
                .unwrap();
            assert_eq!(out, expected);
            assert!(reads.iter().all(|&n| n == 1));
            assert_eq!(
                stem.run_from_reader(
                    |_, _| Err(Error::ReadFailed),
                    &mut out,
                    &mut ring,
                    &mut schedule
                ),
                Err(Error::ReadFailed)
            );
        }
    }
}
