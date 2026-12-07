//! FP32 NCTHW (batch one) kernels for a 3×3×3 video stem. Pooling uses
//! stride two on all axes. Convolution only strides over the image axes.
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

// Accumulate up to three vertical taps before writing back. The const row
// count lets the compiler keep one 3×3 temporal slice of weights in registers.
fn add_patch<const ROWS: usize>(out: &mut [f32], x0: usize, rows: [&[f32]; ROWS], weights: &[f32]) {
    let w = rows[0].len();
    let (kernel, _) = weights.as_chunks::<3>();
    let kernel: &[[f32; 3]; ROWS] = kernel.try_into().unwrap();
    if x0 == 0 {
        for (row, k) in rows.iter().zip(kernel) {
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
        for dst in &mut out[first..last] {
            let mut sum = *dst;
            for (row, k) in rows.iter().zip(kernel) {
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
        for (row, k) in rows.iter().zip(kernel) {
            *dst += row[w - 2] * k[0];
            *dst += row[w - 1] * k[1];
        }
    }
}

struct Filter<'a> {
    input: &'a [f32],
    thw: [usize; 3],
    weights: &'a [f32],
    bias: f32,
}

impl Filter<'_> {
    fn row<const RING: bool>(&self, time: usize, y: usize, x0: usize, out: &mut [f32]) {
        let [t, h, w] = self.thw;
        out.fill(self.bias);
        let center = y * 2;
        for (channel, taps) in self
            .input
            .chunks_exact((if RING { t.min(3) } else { t }) * h * w)
            .zip(self.weights.chunks_exact(27))
        {
            for f in time.saturating_sub(1)..(time + 2).min(t) {
                let slot = if RING { f % 3 } else { f };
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
    fn pool_frame<const RING: bool>(&self, time: usize, out: &mut [f32]) {
        let [t, h, w] = self.thw;
        let (ch, cw) = (h.div_ceil(2), w.div_ceil(2));
        let [pt, ph, pw] = pooled([t, ch, cw]);
        // Private to the executing core, independent of image width. Carry the
        // final convolution sample into the next tile's overlapping left tap.
        let mut tile = [0.; 2 * POOL_TILE];
        for y in 0..ch {
            let mut left = f32::NEG_INFINITY;
            for x0 in (0..pw).step_by(POOL_TILE) {
                let used = (cw - 2 * x0).min(tile.len());
                self.row::<RING>(time, y, 2 * x0, &mut tile[..used]);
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
                for f in consumers(time, pt) {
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
fn consumers(i: usize, n: usize) -> core::ops::Range<usize> {
    i / 2..(i.div_ceil(2) + 1).min(n)
}

pub(crate) struct Stem<'a> {
    pub cthw: [usize; 4],
    pub weights: &'a [f32],
    pub bias: &'a [f32],
    pub relu: bool,
}
impl Stem<'_> {
    fn validate(&self, output: &[f32], pool: bool) -> Result<(), Error> {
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

    fn frame<const RING: bool>(
        &self,
        time: usize,
        input: &[f32],
        output: &mut [f32],
        pool: bool,
        schedule: &mut Schedule,
    ) {
        let [c, t, h, w] = self.cthw;
        let (ch, cw) = (h.div_ceil(2), w.div_ceil(2));
        let volume = output.len() / self.bias.len();
        let cost = (ch * cw).saturating_mul(c * 27);
        schedule
            .executor
            .for_each(output, volume, cost, schedule.checkpoint, &|oc, out| {
                let filter = Filter {
                    input,
                    thw: [t, h, w],
                    weights: &self.weights[oc * c * 27..(oc + 1) * c * 27],
                    bias: self.bias[oc],
                };
                if pool {
                    filter.pool_frame::<RING>(time, out);
                } else {
                    let plane = &mut out[time * ch * cw..(time + 1) * ch * cw];
                    for (y, row) in plane.chunks_exact_mut(cw).enumerate() {
                        filter.row::<RING>(time, y, 0, row);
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
            self.frame::<false>(time, input, output, pool, schedule);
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
        let plane = h * w;
        let mut next = 0;
        for time in 0..t {
            // Read each channel plane once. At time t the only live frames
            // are t-1, t and t+1, including at both padded clip boundaries.
            while next < (time + 2).min(t) {
                for (channel, history) in ring.chunks_exact_mut(frames * plane).enumerate() {
                    let at = (next % 3) * plane;
                    read((channel * t + next) * plane, &mut history[at..at + plane])?;
                }
                next += 1;
            }
            self.frame::<true>(time, ring, output, true, schedule);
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
