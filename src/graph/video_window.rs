//! Exact reuse across overlapping clips of the same video.
use super::{Error, Model, Op, PlaneExecutor, Schedule, Span};
use crate::conv::video::{Stem, consumers, pooled, size};

/// Holds the most recent interior, spatially pooled stem frames in caller-owned
/// memory. A frame is reusable only if both temporal convolution neighbors are
/// inside both clips. Later graph operators still run for every window.
pub struct VideoWindows<'a> {
    model: Model<'a>,
    stem: Stem<'a>,
    output: Span,
    scratch: Span,
    cache: &'a mut [f32],
    frame_size: usize,
    previous: Option<u64>,
}

impl<'a> Model<'a> {
    fn window_stem(&self) -> Result<(Stem<'a>, Span, Span), Error> {
        if self.input().len != 0 {
            return Err(Error::InvalidModel);
        }
        let Some(Op::InputVideoPool {
            cthw,
            weights,
            bias,
            dst,
            scratch,
        }) = self.operations().next().transpose()?
        else {
            return Err(Error::InvalidModel);
        };
        let stem = Stem {
            cthw: cthw.map(|v| v as usize),
            weights: weights.read(self.weights)?,
            bias: bias.read(self.weights)?,
            relu: true,
        };
        Ok((stem, dst, scratch))
    }

    /// Additional FP32 elements for one to T-3 cached interior frames.
    pub fn video_cache_elements(&self, frames: usize) -> Result<usize, Error> {
        let (stem, _, _) = self.window_stem()?;
        let [_, t, h, w] = stem.cthw;
        if frames == 0 || frames > t.saturating_sub(3) {
            return Err(Error::InvalidShape);
        }
        size(&[frames, stem.bias.len(), h.div_ceil(4), w.div_ceil(4)])
    }

    /// Start a new video with an empty cache. Weights and cache remain borrowed.
    pub fn video_windows<'c>(
        &self,
        frames: usize,
        cache: &'c mut [f32],
    ) -> Result<VideoWindows<'c>, Error>
    where
        'a: 'c,
    {
        let required = self.video_cache_elements(frames)?;
        let cache = cache
            .get_mut(..required)
            .ok_or(Error::ScratchTooSmall { required })?;
        let (stem, output, scratch) = self.window_stem()?;
        Ok(VideoWindows {
            model: *self,
            stem,
            output,
            scratch,
            cache,
            frame_size: required / frames,
            previous: None,
        })
    }
}

impl VideoWindows<'_> {
    /// Invalidate retained samples on a source or preprocessing change.
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Evaluate a clip starting at an absolute source-frame number. Equal frame
    /// numbers must identify identical preprocessed pixels until reset. The
    /// reader uses offsets relative to this clip, and may skip cached frames.
    pub fn run(
        &mut self,
        start: u64,
        arena: &mut [f32],
        mut read: impl FnMut(usize, &mut [f32]) -> Result<(), Error>,
        mut completed: impl FnMut(),
        mut checkpoint: impl FnMut(),
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        let [c, t, h, w] = self.stem.cthw;
        start.checked_add(t as u64 - 1).ok_or(Error::SizeOverflow)?;
        let arena = arena
            .get_mut(..self.model.arena_elements())
            .ok_or(Error::ScratchTooSmall {
                required: self.model.arena_elements(),
            })?;
        let [out, ring] = arena
            .get_disjoint_mut([self.output.range()?, self.scratch.range()?])
            .map_err(|_| Error::InvalidModel)?;
        self.stem.validate(out, true)?;
        if ring.len() != size(&[c, t.min(3), h, w])? {
            return Err(Error::InvalidModel);
        }
        let [pt, ph, pw] = pooled([t, h.div_ceil(2), w.div_ceil(2)]);
        let plane = ph * pw;
        let count = self.cache.len() / self.frame_size;
        let first_saved = t - 1 - count;
        // Invalidate before writing. A failed reader or graph run can be retried cold.
        let old = self
            .previous
            .take()
            .filter(|&old| old < start)
            .map(|old| old + first_saved as u64..old + (t - 1) as u64);
        let mut schedule = Schedule {
            executor,
            checkpoint: &mut checkpoint,
        };
        out.fill(0.);
        let mut next = 0;
        for i in 0..t {
            let absolute = start + i as u64;
            let hit = i > 0 && i + 1 < t && old.as_ref().is_some_and(|r| r.contains(&absolute));
            if !hit {
                self.stem.read_neighbors(i, &mut next, ring, &mut read)?;
            }
            let destinations = consumers(i, pt);
            if !hit && !(first_saved..t - 1).contains(&i) {
                self.stem
                    .frame(i, ring, out, Some(destinations), &mut schedule);
                continue;
            }
            // New writes past the end of the old interval can only overwrite
            // slots whose absolute timestamps were already consumed.
            let slot = (absolute % count as u64) as usize * self.frame_size;
            let frame = &mut self.cache[slot..][..self.frame_size];
            if !hit {
                frame.fill(0.);
                self.stem.frame(i, ring, frame, Some(0..1), &mut schedule);
            }
            for (channel, pixels) in out
                .chunks_exact_mut(pt * plane)
                .zip(frame.chunks_exact(plane))
            {
                for f in destinations.clone() {
                    for (o, &v) in channel[f * plane..][..plane].iter_mut().zip(pixels) {
                        *o = o.max(v);
                    }
                }
            }
        }
        completed();
        for op in self.model.operations().skip(1) {
            op?.execute_with(self.model.weights, arena, &mut schedule)?;
            completed();
        }
        self.previous = Some(start);
        Ok(())
    }
}
