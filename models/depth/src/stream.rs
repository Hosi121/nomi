//! Compute the high-resolution DPT path in scan order. Each consumer requests
//! a range in full-image coordinates. Only missing rows reach its producer.
use super::{
    Error, Image, Map, Model, ModelIo, PATCH, Result, bilinear, head::Filter, pyramid::Pyramid,
    resize::Bilinear,
};
use core::ops::Range;

fn halo(rows: &Range<usize>, h: usize) -> Range<usize> {
    rows.start.saturating_sub(1)..(rows.end + 1).min(h)
}

impl Map {
    fn copy_rows(&self, rows: Range<usize>, out: &mut Map, start: usize) {
        let w = self.image.width;
        let n = rows.len() * w;
        for (src, dst) in self
            .data
            .chunks_exact(self.image.height * w)
            .zip(out.data.chunks_exact_mut(out.image.height * w))
        {
            dst[start * w..][..n].copy_from_slice(&src[rows.start * w..][..n]);
        }
    }

    fn rows(&self, rows: Range<usize>) -> Result<Self> {
        let mut out = Self::new(self.image.channels, rows.len(), self.image.width)?;
        self.copy_rows(rows, &mut out, 0);
        Ok(out)
    }
}

// Two consecutive requests for a 3x3 convolution overlap by two input
// rows. Bilinear interpolation needs at most the same two neighbors.
#[derive(Default)]
struct Window {
    end: usize,
    tail: Option<Map>,
}

impl Window {
    fn missing(&self, need: &Range<usize>) -> Range<usize> {
        self.end.max(need.start)..need.end
    }

    fn get(
        &mut self,
        need: Range<usize>,
        make: impl FnOnce(Range<usize>) -> Result<Map>,
    ) -> Result<Map> {
        if need.is_empty() || need.start > self.end || self.end - need.start > 2 {
            return Err(Error::Shape);
        }
        let new = self.missing(&need);
        let shared = self.end - need.start;
        let out = if shared == 0 {
            make(new)?
        } else {
            let old = self.tail.as_ref().ok_or(Error::Shape)?;
            let offset = 2 - shared;
            // Finish upstream work before allocating our destination. Keeping
            // all downstream bands live during this call would add their sizes.
            let more = (!new.is_empty()).then(|| make(new)).transpose()?;
            let mut out = Map::new(old.image.channels, need.len(), old.image.width)?;
            old.copy_rows(offset..offset + shared.min(need.len()), &mut out, 0);
            if let Some(more) = more {
                more.copy_rows(0..more.image.height, &mut out, shared);
            }
            out
        };
        if out.image.height != need.len() {
            return Err(Error::Shape);
        }
        if need.end > self.end {
            let tail = match &mut self.tail {
                Some(tail) => tail,
                slot => slot.insert(Map::new(out.image.channels, 2, out.image.width)?),
            };
            let kept = need.len().min(2);
            if kept == 1 && self.end > 0 {
                let w = tail.image.width;
                for pair in tail.data.chunks_exact_mut(2 * w) {
                    pair.copy_within(w.., 0);
                }
            }
            out.copy_rows(need.len() - kept..need.len(), tail, 2 - kept);
            self.end = need.end;
        }
        Ok(out)
    }
}

struct Residual {
    first: Filter,
    second: Filter,
    source: Window,
    middle: Window,
}

impl Residual {
    fn read(model: &mut Model<impl ModelIo>) -> Result<Self> {
        Ok(Self {
            first: Filter::read(model, 64, 64, 3)?,
            second: Filter::read(model, 64, 64, 3)?,
            source: Window::default(),
            middle: Window::default(),
        })
    }

    /// Past rows can be replaced immediately. The source window has
    /// already saved the two rows still needed by future convolutions.
    fn apply(mut self, io: &impl ModelIo, x: &mut Map, step: usize) -> Result<()> {
        let h = x.image.height;
        for first in (0..h).step_by(step) {
            let rows = first..(first + step).min(h);
            let out = self.band(io, x.image, rows, |r| x.rows(r))?;
            out.copy_rows(0..out.image.height, x, first);
        }
        Ok(())
    }

    fn band(
        &mut self,
        io: &impl ModelIo,
        image: Image,
        rows: Range<usize>,
        produce: impl FnOnce(Range<usize>) -> Result<Map>,
    ) -> Result<Map> {
        let mid = halo(&rows, image.height);
        let fresh = self.middle.missing(&mid);
        let input = if fresh.is_empty() {
            rows.clone()
        } else {
            halo(&fresh, image.height)
        };
        let mut x = self.source.get(input.clone(), produce)?;
        let skip = x.rows(rows.start - input.start..rows.end - input.start)?;
        let middle = self.middle.get(mid, |new| {
            x.relu();
            let mut y = self.first.band(io, image, new, &x)?;
            y.relu();
            Ok(y)
        })?;
        drop(x);
        let mut y = self.second.band(io, image, rows, &middle)?;
        y.add(&skip)?;
        Ok(y)
    }
}

struct Upsample<'a> {
    source: &'a Map,
    expand: Filter,
    project: Filter,
    patches: Window,
    pixels: Window,
}

impl Upsample<'_> {
    fn band(&mut self, io: &impl ModelIo, rows: Range<usize>) -> Result<Map> {
        let w = self.source.image.width;
        let image = Image {
            height: 4 * self.source.image.height,
            width: 4 * w,
            channels: 48,
        };
        let x = self.pixels.get(halo(&rows, image.height), |new| {
            let first = new.start / 4;
            let patches = self.patches.get(first..new.end.div_ceil(4), |tile| {
                self.expand.point(io, &self.source.rows(tile)?)
            })?;
            let mut out = Map::new(48, new.len(), 4 * w)?;
            for (c, dst) in out.data.chunks_exact_mut(new.len() * 4 * w).enumerate() {
                for (y, row) in new.clone().zip(dst.chunks_exact_mut(4 * w)) {
                    let base = (c * 16 + y % 4 * 4) * patches.image.height + y / 4 - first;
                    for (i, block) in row.chunks_exact_mut(4).enumerate() {
                        for (j, x) in block.iter_mut().enumerate() {
                            *x = patches.data[(base + j * patches.image.height) * w + i];
                        }
                    }
                }
            }
            Ok(out)
        })?;
        self.project.band(io, image, rows, &x)
    }
}

impl<I: ModelIo> Model<'_, I> {
    // The four skip blocks are serialized fine to coarse. Consume them in
    // the opposite order so only one previous fusion map is live.
    pub(super) fn stream_head(&mut self, pyramid: &Pyramid, step: Option<usize>) -> Result<Map> {
        let mut prev = None;
        for i in (0..4).rev() {
            let mut local = None;
            let (mut block, projected) = pyramid.block(self.io, i, &mut local)?;
            if i == 0
                && let Some(step) = step
            {
                let up = Upsample {
                    source: projected,
                    expand: Filter::read(&mut block, 48, 48 * 16, 1)?,
                    project: Filter::with_bias(&mut block, 48, 64, 3, false)?,
                    patches: Window::default(),
                    pixels: Window::default(),
                };
                if block.pos != block.end {
                    return Err(Error::Format);
                }
                return self.finish_rows(prev.ok_or(Error::Shape)?, up, step);
            }
            if i == 1
                && let Some(step) = step
            {
                // The 74x74 residual maps would need several consecutive
                // 1.4 MB allocations. Reuse each one in row order instead.
                let mut skip = block.reassemble_projected(projected, i)?;
                if block.pos != block.end {
                    return Err(Error::Format);
                }
                let fuse = Filter::read(self, 64, 64, 1)?;
                Residual::read(self)?.apply(self.io, &mut skip, step)?;
                let raw = bilinear(
                    self.io,
                    &prev.take().ok_or(Error::Shape)?,
                    skip.image.height,
                    skip.image.width,
                )?;
                let mut y = fuse.point(self.io, &raw)?;
                drop(raw);
                y.add(&skip)?;
                drop(skip);
                Residual::read(self)?.apply(self.io, &mut y, step)?;
                prev = Some(y);
                continue;
            }
            let expanded_skip;
            let skip = if i < 2 {
                expanded_skip = block.reassemble_projected(projected, i)?;
                &expanded_skip
            } else {
                projected
            };
            if block.pos != block.end {
                return Err(Error::Format);
            }
            prev = Some(if let Some(fused) = prev.take() {
                let expanded = bilinear(self.io, &fused, skip.image.height, skip.image.width)?;
                drop(fused);
                let mut y = self.point(&expanded, 64)?;
                drop(expanded);
                y.add(&self.residual_conv(skip)?)?;
                self.residual_conv(&y)?
            } else {
                self.residual_conv(skip)?
            });
        }
        let fused = prev.ok_or(Error::Shape)?;
        let (h, w) = (fused.image.height / 4, fused.image.width / 4);
        self.output_head(fused, h, w)
    }

    fn finish_rows(&mut self, prev: Map, mut up: Upsample<'_>, step: usize) -> Result<Map> {
        let (h, w) = (up.source.image.height, up.source.image.width);
        let low = Image {
            channels: 64,
            height: h * 4,
            width: w * 4,
        };
        let mid = Image {
            channels: 64,
            height: h * 8,
            width: w * 8,
        };
        let high = Image {
            channels: 32,
            height: h * PATCH,
            width: w * PATCH,
        };
        let fuse = Filter::read(self, 64, 64, 1)?;
        let mut left = Residual::read(self)?;
        let mut right = Residual::read(self)?;
        let projection = Filter::read(self, 64, 64, 1)?;
        let reduce = Filter::read(self, 64, 32, 3)?;
        let predict = Filter::read(self, 32, 32, 3)?;
        #[cfg(all(feature = "replay", not(target_os = "none")))]
        predict.observe(self.io)?;
        let output = Filter::read(self, 32, 1, 1)?;
        let join = Bilinear::new(&prev, low.height, low.width)?;
        let expand = Bilinear::dimensions(low.height, low.width, mid.height, mid.width)?;
        let resize = Bilinear::dimensions(mid.height, mid.width, high.height, high.width)?;
        let mut fused = Window::default();
        let mut projected = Window::default();
        let mut reduced = Window::default();
        let mut resized = Window::default();
        let mut depth = Map::new(1, high.height, high.width)?;
        let io = &*self.io;
        let mut low_rows = |rows: Range<usize>| {
            right.band(io, low, rows, |rows| {
                let skip = left.band(io, low, rows.clone(), |r| up.band(io, r))?;
                let mut raw = Map::new(64, rows.len(), low.width)?;
                join.fill_band(io, &prev, 0, rows, &mut raw.data);
                let mut y = fuse.point(io, &raw)?;
                y.add(&skip)?;
                Ok(y)
            })
        };
        let mut mid_rows = |rows: Range<usize>| {
            let input = projected.get(halo(&rows, mid.height), |new| {
                let needed = expand.input_rows(new.clone());
                let src = fused.get(needed.clone(), &mut low_rows)?;
                let mut raw = Map::new(64, new.len(), mid.width)?;
                expand.fill_band(io, &src, needed.start, new, &mut raw.data);
                projection.point(io, &raw)
            })?;
            reduce.band(io, mid, rows, &input)
        };
        for first in (0..high.height).step_by(step) {
            let rows = first..(first + step).min(high.height);
            let input = resized.get(halo(&rows, high.height), |new| {
                let needed = resize.input_rows(new.clone());
                let src = reduced.get(needed.clone(), &mut mid_rows)?;
                let mut raw = Map::new(32, new.len(), high.width)?;
                resize.fill_band(io, &src, needed.start, new, &mut raw.data);
                Ok(raw)
            })?;
            #[cfg(all(feature = "replay", not(target_os = "none")))]
            if super::replay::BANDS.contains(&first) {
                io.observe_f32("predict", &input.data)?;
            }
            let hidden = predict.relu_band(io, high, rows.clone(), &input)?;
            let dst = &mut depth.data[rows.start * high.width..rows.end * high.width];
            output
                .layer(hidden.image)?
                .run_scheduled(&hidden.data, dst, io.planes())
                .map_err(|_| Error::Shape)?;
        }
        Ok(depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EMBED;
    use alloc::vec::Vec;

    fn sample(i: usize) -> f32 {
        let x = (i as u32).wrapping_mul(0x9e37_79b9);
        ((x >> 9) as f32 / 8388608.0 - 0.5) * 0.086
    }

    #[test]
    fn windows_compute_each_row_once_even_across_one_row_steps() {
        let mut window = Window::default();
        let mut made = 0;
        for need in [0..1, 1..2, 0..2, 1..5, 3..4, 4..7, 5..9] {
            let band = window
                .get(need.clone(), |new| {
                    assert_eq!(new.start, made);
                    made = new.end;
                    let mut map = Map::new(3, new.len(), 5)?;
                    for (c, plane) in map.data.chunks_exact_mut(new.len() * 5).enumerate() {
                        for (i, x) in plane.iter_mut().enumerate() {
                            *x = (c * 100 + new.start * 5 + i) as f32;
                        }
                    }
                    Ok(map)
                })
                .unwrap();
            for (c, plane) in band.data.chunks_exact(need.len() * 5).enumerate() {
                for (i, &x) in plane.iter().enumerate() {
                    assert_eq!(x, (c * 100 + need.start * 5 + i) as f32);
                }
            }
        }
        assert_eq!(made, 9);
        for bad in [0..2, 9..9, 10..12] {
            assert!(matches!(
                window.get(bad, |_| unreachable!()),
                Err(Error::Shape)
            ));
        }
        assert!(matches!(
            window.get(8..10, |_| Err(Error::Io)),
            Err(Error::Io)
        ));
        assert_eq!(window.end, 9);
    }

    // Derive every parameter from its file offset. The two readers exercise
    // different orders and chunk sizes without a checkpoint in the test tree.
    #[derive(Default)]
    struct Weights {
        scratch: [Vec<u8>; 4],
        reads: Vec<Range<u64>>,
    }

    impl Weights {
        fn check_read_once(&mut self, end: u64) {
            self.reads.sort_unstable_by_key(|r| r.start);
            let mut pos = 0;
            for part in self.reads.drain(..) {
                assert_eq!(part.start, pos);
                pos = part.end;
            }
            assert_eq!(pos, end);
        }
    }

    impl ModelIo for Weights {
        fn len(&mut self, _: u32) -> Result<u64> {
            Ok(10_622_660)
        }
        fn read(&mut self, file: u32, at: u64, out: &mut [u8]) -> Result<()> {
            if file != 0 {
                let buffer = &self.scratch[(file - 3) as usize];
                out.copy_from_slice(&buffer[at as usize..][..out.len()]);
                return Ok(());
            }
            self.reads.push(at..at + out.len() as u64);
            assert!(at.is_multiple_of(4) && out.len().is_multiple_of(4));
            assert!(at + out.len() as u64 <= self.len(file)?);
            for (i, dst) in out.chunks_exact_mut(4).enumerate() {
                dst.copy_from_slice(&sample(at as usize / 4 + i).to_le_bytes());
            }
            Ok(())
        }
        fn write(&mut self, file: u32, at: u64, data: &[u8]) -> Result<()> {
            let buffer = &mut self.scratch[(file - 3) as usize];
            let end = at as usize + data.len();
            buffer.resize(end.max(buffer.len()), 0);
            buffer[at as usize..end].copy_from_slice(data);
            Ok(())
        }
    }

    #[test]
    fn reversed_fusion_and_row_pipeline_match_full_maps_bit_for_bit() {
        let (h, w) = (2, 3);
        let taps = || -> Vec<_> {
            (0..4)
                .map(|stage| {
                    let mut tap = Map::new(EMBED, h, w).unwrap();
                    for (i, x) in tap.data.iter_mut().enumerate() {
                        *x = sample(13_337 * stage + i) * 40.0;
                    }
                    tap
                })
                .collect()
        };
        let mut io = Weights::default();
        let end = io.len(0).unwrap();
        let mut model = Model {
            io: &mut io,
            pos: 0,
            end,
        };
        let expected = model.resident_head(h, w, taps()).unwrap();
        assert_eq!(model.pos, end);
        assert!(expected.data.windows(2).any(|p| p[0] != p[1]));
        model.io.check_read_once(end);
        // Compare both backing stores and the low-memory disk fallback.
        let needed = crate::encoder::workspace_bytes(h * w + 3);
        for (spill, step, free) in [
            (false, Some(28), None),
            (true, Some(8), Some(needed)),
            (true, Some(8), Some(needed - 1)),
            (true, Some(1), None),
            (false, None, None),
            (true, None, None),
            (true, None, Some(needed)),
        ] {
            model.pos = 0;
            let mut pyramid = Pyramid::read_layout(&mut model).unwrap();
            if let Some(bytes) = free {
                pyramid
                    .reserve_taps(&crate::TestIo(bytes), h, w, needed)
                    .unwrap();
            }
            for (i, tap) in taps().into_iter().enumerate() {
                let mut padded = tap.token_rows(h * w + 3, 1).unwrap();
                for row in padded.data.chunks_exact_mut(h * w + 3) {
                    row[0] = -111.;
                    row[h * w + 1..].fill(222.);
                }
                pyramid
                    .capture(&mut model, i, padded, [h, w], spill)
                    .unwrap();
            }
            assert_eq!(
                model.io.scratch[0].len(),
                if spill && free.unwrap_or(0) < needed {
                    208 * h * w * 4
                } else {
                    0
                }
            );
            let actual = if spill && step.is_none() {
                model.disk_head(h, w, &pyramid)
            } else {
                model.stream_head(&pyramid, step)
            }
            .unwrap();
            model.io.check_read_once(end);
            assert_eq!(model.pos, end);
            assert_eq!(actual.image, expected.image);
            for (&a, &b) in actual.data.iter().zip(expected.data.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            model.io.scratch = Default::default();
            if !spill && step.is_some() {
                model.pos = pyramid.fusion;
                model.end = end - 4;
                assert!(matches!(
                    model.stream_head(&pyramid, step),
                    Err(Error::Format)
                ));
                model.io.reads.clear();
                model.end = end;
            }
        }
    }
}
