//! RGB888 preprocessing and distributional YOLO11 detection heads.
use crate::{Error, sigmoid};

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
        let Self {
            width,
            height,
            side,
            scaled_w,
            scaled_h,
            left,
            top,
        } = self;
        if width.checked_mul(height).and_then(|v| v.checked_mul(3)) != Some(rgb.len())
            || side.checked_mul(side).and_then(|v| v.checked_mul(3)) != Some(output.len())
        {
            return Err(Error::Length);
        }
        let plane = side * side;
        output.fill(114. / 255.);
        let coord = |i: usize, src: usize, dst: usize| {
            let f =
                ((i as f32 + 0.5) * (src as f32 / dst as f32) - 0.5).clamp(0., (src - 1) as f32);
            let a = (f as usize).min(src - 1);
            (a, (a + 1).min(src - 1), f - a as f32)
        };
        for y in 0..scaled_h {
            let (y0, y1, dy) = coord(y, height, scaled_h);
            for x in 0..scaled_w {
                let (x0, x1, dx) = coord(x, width, scaled_w);
                let at = |y, x, c| f32::from(rgb[(y * width + x) * 3 + c]);
                for c in 0..3 {
                    let a = at(y0, x0, c) * (1. - dx) + at(y0, x1, c) * dx;
                    let b = at(y1, x0, c) * (1. - dx) + at(y1, x1, c) * dx;
                    output[c * plane + (top + y) * side + left + x] =
                        (a * (1. - dy) + b * dy) / 255.;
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

fn dfl(data: &[f32], plane: usize, point: usize) -> f32 {
    let max = data
        .chunks_exact(plane)
        .map(|c| c[point])
        .fold(f32::NEG_INFINITY, f32::max);
    let (mut sum, mut weighted) = (0., 0.);
    for (i, c) in data.chunks_exact(plane).enumerate() {
        let p = libm::expf(c[point] - max);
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
    if !(0.0..1.0).contains(&score_threshold)
        || score_threshold == 0.0
        || !(0.0..1.0).contains(&iou_threshold)
    {
        return Err(Error::InvalidShape);
    }
    let threshold = libm::logf(score_threshold / (1. - score_threshold));
    for h in heads {
        let plane = h.width.checked_mul(h.height).ok_or(Error::SizeOverflow)?;
        if plane == 0
            || h.stride == 0
            || h.width.checked_mul(h.stride) != Some(transform.side)
            || h.height.checked_mul(h.stride) != Some(transform.side)
            || plane.checked_mul(64) != Some(h.boxes.len())
            || h.scores.is_empty()
            || !h.scores.len().is_multiple_of(plane)
        {
            return Err(Error::InvalidShape);
        }
    }
    let mut kept = 0;
    while kept < result.len() {
        let mut best = None;
        let mut max = threshold;
        for h in heads {
            let plane = h.width * h.height;
            for point in 0..plane {
                let mut value = max;
                let mut category = None;
                for (class, c) in h.scores.chunks_exact(plane).enumerate() {
                    if c[point] > value {
                        value = c[point];
                        category = Some(class);
                    }
                }
                let Some(class) = category else { continue };
                let stride = h.stride as f32;
                let cx = (point % h.width) as f32 + 0.5;
                let cy = (point / h.width) as f32 + 0.5;
                let mut sides = [0.; 4];
                for (s, data) in sides.iter_mut().zip(h.boxes.chunks_exact(16 * plane)) {
                    *s = dfl(data, plane, point);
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
