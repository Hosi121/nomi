//! RGB888 preprocessing and distributional YOLO11 detection heads.
use crate::{Error, quant::Rounding, sigmoid};

#[derive(Clone, Copy, Debug)]
pub struct Letterbox {
    width: usize,
    height: usize,
    side: usize,
    scaled_w: usize,
    scaled_h: usize,
    left: usize,
    top: usize,
}

impl Letterbox {
    pub fn new(width: usize, height: usize, side: usize) -> Result<Self, Error> {
        if width == 0 || height == 0 || side == 0 {
            return Err(Error::InvalidShape);
        }
        // Integer rounding keeps both the resize and the coordinate transform consistent.
        let long = width.max(height);
        let scaled = |n: usize| {
            n.checked_mul(side)
                .and_then(|v| v.checked_add(long / 2))
                .map(|v| (v / long).max(1))
                .ok_or(Error::SizeOverflow)
        };
        let (scaled_w, scaled_h) = (scaled(width)?, scaled(height)?);
        Ok(Self {
            width,
            height,
            side,
            scaled_w,
            scaled_h,
            left: (side - scaled_w) / 2,
            top: (side - scaled_h) / 2,
        })
    }

    /// Resize with bilinear half-pixel centers. Fill padding with RGB value 114.
    pub fn prepare(self, rgb: &[u8], output: &mut [f32]) -> Result<(), Error> {
        let plane = self
            .side
            .checked_mul(self.side)
            .ok_or(Error::SizeOverflow)?;
        if plane.checked_mul(3) != Some(output.len()) {
            return Err(Error::Length);
        }
        output.fill(114. / 255.);
        self.resize(rgb, 0..self.side, 0..3, |pixel, c, v| {
            output[c * plane + pixel] = v
        })
    }

    /// Fill consecutive rows of one CHW channel using the same letterbox
    /// geometry and FP32 interpolation as the full-frame path.
    pub fn prepare_rows(
        self,
        rgb: &[u8],
        channel: usize,
        first: usize,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let rows = out.len() / self.side;
        if channel >= 3
            || !out.len().is_multiple_of(self.side)
            || first > self.side
            || rows > self.side - first
        {
            return Err(Error::Length);
        }
        let offset = first.checked_mul(self.side).ok_or(Error::SizeOverflow)?;
        self.side
            .checked_mul(self.side)
            .ok_or(Error::SizeOverflow)?;
        out.fill(114. / 255.);
        self.resize(
            rgb,
            first..first + rows,
            channel..channel + 1,
            |pixel, _, v| out[pixel - offset] = v,
        )
    }

    /// Write normalized, symmetrically quantized RGB directly in NHWC order.
    pub fn prepare_i8(
        self,
        rgb: &[u8],
        output: &mut [i8],
        exponent: i32,
        rounding: Rounding,
    ) -> Result<(), Error> {
        if self
            .side
            .checked_mul(self.side)
            .and_then(|v| v.checked_mul(3))
            != Some(output.len())
        {
            return Err(Error::Length);
        }
        self.prepare_i8_rows(rgb, 0, output, exponent, rounding)
    }

    /// Quantize complete rows of the letterboxed NHWC image.
    pub fn prepare_i8_rows(
        self,
        rgb: &[u8],
        row: usize,
        out: &mut [i8],
        exponent: i32,
        rounding: Rounding,
    ) -> Result<(), Error> {
        let pitch = self.side.checked_mul(3).ok_or(Error::SizeOverflow)?;
        let end = row
            .checked_add(out.len() / pitch)
            .ok_or(Error::SizeOverflow)?;
        if !out.len().is_multiple_of(pitch) || end > self.side {
            return Err(Error::Length);
        }
        if !(-126..=126).contains(&exponent) {
            return Err(Error::InvalidQuantization);
        }
        let scale = libm::scalbnf(1., -exponent);
        let encode = |v: f32| rounding.to_i8(v * scale);
        out.fill(encode(114. / 255.));
        self.resize(rgb, row..end, 0..3, |pixel, c, v| {
            out[(pixel - row * self.side) * 3 + c] = encode(v)
        })
    }

    fn resize(
        self,
        rgb: &[u8],
        rows: core::ops::Range<usize>,
        channels: core::ops::Range<usize>,
        mut write: impl FnMut(usize, usize, f32),
    ) -> Result<(), Error> {
        let Self {
            width,
            height,
            side,
            scaled_w,
            scaled_h,
            left,
            top,
        } = self;
        if width.checked_mul(height).and_then(|v| v.checked_mul(3)) != Some(rgb.len()) {
            return Err(Error::Length);
        }
        let coord = |i: usize, src: usize, dst: usize| {
            let f =
                ((i as f32 + 0.5) * (src as f32 / dst as f32) - 0.5).clamp(0., (src - 1) as f32);
            let a = (f as usize).min(src - 1);
            (a, (a + 1).min(src - 1), f - a as f32)
        };
        for y in rows.start.saturating_sub(top)..rows.end.saturating_sub(top).min(scaled_h) {
            let (y0, y1, dy) = coord(y, height, scaled_h);
            for x in 0..scaled_w {
                let (x0, x1, dx) = coord(x, width, scaled_w);
                let at = |y, x, c| f32::from(rgb[(y * width + x) * 3 + c]);
                for c in channels.clone() {
                    let a = at(y0, x0, c) * (1. - dx) + at(y0, x1, c) * dx;
                    let b = at(y1, x0, c) * (1. - dx) + at(y1, x1, c) * dx;
                    write(
                        (top + y) * side + left + x,
                        c,
                        (a * (1. - dy) + b * dy) / 255.,
                    );
                }
            }
        }
        Ok(())
    }

    fn unpad(self, b: [f32; 4]) -> [i32; 4] {
        let sx = self.width as f32 / self.scaled_w as f32;
        let sy = self.height as f32 / self.scaled_h as f32;
        [
            ((b[0] - self.left as f32) * sx) as i32,
            ((b[1] - self.top as f32) * sy) as i32,
            ((b[2] - self.left as f32) * sx) as i32,
            ((b[3] - self.top as f32) * sy) as i32,
        ]
    }
}

#[derive(Clone, Copy)]
pub struct Head<'a> {
    pub boxes: &'a [f32],
    pub scores: &'a [f32],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Detection {
    pub class: usize,
    pub score: f32,
    pub xyxy: [i32; 4],
}

fn overlap(a: [i32; 4], b: [i32; 4]) -> f32 {
    let area = |x: [i32; 4]| {
        (i64::from(x[2]) - i64::from(x[0]) + 1).max(0) as f32
            * (i64::from(x[3]) - i64::from(x[1]) + 1).max(0) as f32
    };
    let intersection = area([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]);
    intersection / (area(a) + area(b) - intersection)
}

/// Quantized detection head in HWC order. Scales are 2 raised to the
/// corresponding output tensor exponent. Boxes contain 4 groups of 16 bins.
#[derive(Clone, Copy)]
pub struct QuantHead<'a> {
    pub boxes: &'a [i8],
    pub scores: &'a [i8],
    pub box_scale: f32,
    pub score_scale: f32,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

trait ReadHead {
    fn geometry(&self) -> (usize, usize, usize);
    fn lengths(&self) -> (usize, usize);
    fn score(&self, point: usize, class: usize, plane: usize, classes: usize) -> f32;
    fn bin(&self, point: usize, channel: usize, plane: usize) -> f32;
}
impl ReadHead for Head<'_> {
    fn geometry(&self) -> (usize, usize, usize) {
        (self.width, self.height, self.stride)
    }
    fn lengths(&self) -> (usize, usize) {
        (self.boxes.len(), self.scores.len())
    }
    fn score(&self, point: usize, class: usize, plane: usize, _: usize) -> f32 {
        self.scores[class * plane + point]
    }
    fn bin(&self, point: usize, channel: usize, plane: usize) -> f32 {
        self.boxes[channel * plane + point]
    }
}
impl ReadHead for QuantHead<'_> {
    fn geometry(&self) -> (usize, usize, usize) {
        (self.width, self.height, self.stride)
    }
    fn lengths(&self) -> (usize, usize) {
        (self.boxes.len(), self.scores.len())
    }
    fn score(&self, point: usize, class: usize, _: usize, classes: usize) -> f32 {
        f32::from(self.scores[point * classes + class]) * self.score_scale
    }
    fn bin(&self, point: usize, channel: usize, _: usize) -> f32 {
        f32::from(self.boxes[point * 64 + channel]) * self.box_scale
    }
}
fn dfl(head: &impl ReadHead, side: usize, plane: usize, point: usize) -> f32 {
    let bin = |i| head.bin(point, side * 16 + i, plane);
    let max = (0..16).map(bin).fold(f32::NEG_INFINITY, f32::max);
    let (mut sum, mut weighted) = (0., 0.);
    for i in 0..16 {
        let p = libm::expf(bin(i) - max);
        sum += p;
        weighted += i as f32 * p;
    }
    weighted / sum
}

/// Exact class-agnostic greedy NMS with storage bounded by the requested result count.
/// All classes at a single cell have identical boxes, so only its best class can survive.
pub fn detect(
    heads: &[Head<'_>],
    transform: Letterbox,
    score_threshold: f32,
    iou_threshold: f32,
    result: &mut [Detection],
) -> Result<usize, Error> {
    decode(heads, transform, score_threshold, iou_threshold, result)
}

/// Decode quantized HWC heads directly from the activation arena.
pub fn detect_i8(
    heads: &[QuantHead<'_>],
    transform: Letterbox,
    score_threshold: f32,
    iou_threshold: f32,
    result: &mut [Detection],
) -> Result<usize, Error> {
    if heads.iter().any(|h| {
        [h.box_scale, h.score_scale]
            .into_iter()
            .any(|s| !s.is_finite() || s <= 0.)
    }) {
        return Err(Error::InvalidQuantization);
    }
    decode(heads, transform, score_threshold, iou_threshold, result)
}

fn decode(
    heads: &[impl ReadHead],
    transform: Letterbox,
    score_threshold: f32,
    iou_threshold: f32,
    result: &mut [Detection],
) -> Result<usize, Error> {
    if !(0.0..1.0).contains(&score_threshold)
        || score_threshold == 0.0
        || !(0.0..1.0).contains(&iou_threshold)
    {
        return Err(Error::InvalidShape);
    }
    let threshold = libm::logf(score_threshold / (1. - score_threshold));
    for h in heads {
        let (width, height, stride) = h.geometry();
        let (nbox, nscore) = h.lengths();
        let plane = width.checked_mul(height).ok_or(Error::SizeOverflow)?;
        if plane == 0
            || stride == 0
            || width.checked_mul(stride) != Some(transform.side)
            || height.checked_mul(stride) != Some(transform.side)
            || plane.checked_mul(64) != Some(nbox)
            || nscore == 0
            || !nscore.is_multiple_of(plane)
        {
            return Err(Error::InvalidShape);
        }
    }
    let mut kept = 0;
    while kept < result.len() {
        let mut best = None;
        let mut max = threshold;
        for h in heads {
            let (width, height, stride) = h.geometry();
            let plane = width * height;
            let classes = h.lengths().1 / plane;
            for point in 0..plane {
                let mut value = max;
                let mut category = None;
                for class in 0..classes {
                    let logit = h.score(point, class, plane, classes);
                    if logit > value {
                        value = logit;
                        category = Some(class);
                    }
                }
                let Some(class) = category else { continue };
                let stride = stride as f32;
                let cx = (point % width) as f32 + 0.5;
                let cy = (point / width) as f32 + 0.5;
                let mut sides = [0.; 4];
                for (side, s) in sides.iter_mut().enumerate() {
                    *s = dfl(h, side, plane, point);
                }
                let xyxy = transform.unpad([
                    (cx - sides[0]) * stride,
                    (cy - sides[1]) * stride,
                    (cx + sides[2]) * stride,
                    (cy + sides[3]) * stride,
                ]);
                if result[..kept]
                    .iter()
                    .any(|r| overlap(xyxy, r.xyxy) > iou_threshold)
                {
                    continue;
                }
                max = value;
                best = Some(Detection {
                    class,
                    score: sigmoid(value),
                    xyxy,
                });
            }
        }
        let Some(d) = best else {
            break;
        };
        result[kept] = d;
        kept += 1;
    }
    for d in &mut result[..kept] {
        for i in [0, 2] {
            d.xyxy[i] = d.xyxy[i].clamp(0, (transform.width - 1).min(i32::MAX as usize) as i32);
        }
        for i in [1, 3] {
            d.xyxy[i] = d.xyxy[i].clamp(0, (transform.height - 1).min(i32::MAX as usize) as i32);
        }
    }
    Ok(kept)
}
