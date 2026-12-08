//! FastSAM-s uses the YOLOv8 distributional box head and 32 mask prototypes.
use super::{Error, ModelIo, Tensor, Vec, filled, tensor};
use core::ops::Range;

#[derive(Clone, Copy)]
struct Detection {
    xyxy: [f32; 4],
    score: f32,
    coeff_id: u32,
    anchor: usize,
}

fn distance(logits: &Tensor, anchor: usize, axis: usize) -> f32 {
    let area = logits.side * logits.side;
    let bin = |i: usize| logits.values[(16 * axis + i) * area + anchor];
    let max = (0..16).map(bin).fold(f32::NEG_INFINITY, f32::max);
    let (mut total, mut weighted) = (0., 0.);
    for i in 0..16 {
        let probability = libm::expf(bin(i) - max);
        total += probability;
        weighted += probability * i as f32;
    }
    weighted / total
}

fn proposals(bank: &[Option<Tensor>], heads: &[u32], side: usize) -> Result<Vec<Detection>, Error> {
    let mut candidates = Vec::new();
    for (index, ids) in heads.chunks_exact(3).enumerate() {
        let boxes = tensor(bank, ids[0])?;
        let class = tensor(bank, ids[1])?;
        let coeff = tensor(bank, ids[2])?;
        let stride = 8 << index;
        let n = side / stride;
        if boxes.channels != 64
            || class.channels != 1
            || coeff.channels != 32
            || boxes.side != n
            || class.side != n
            || coeff.side != n
        {
            return Err(Error::Shape);
        }
        for (anchor, &logit) in class.values.iter().enumerate() {
            let score = nomi::sigmoid(logit);
            if score <= 0.25 {
                continue;
            }
            let x = (anchor % n) as f32 + 0.5;
            let y = (anchor / n) as f32 + 0.5;
            let [l, t, r, b] = core::array::from_fn(|axis| distance(boxes, anchor, axis));
            let xyxy = [x - l, y - t, x + r, y + b].map(|v| v * stride as f32);
            candidates.try_reserve(1).map_err(|_| Error::Memory)?;
            candidates.push(Detection {
                xyxy,
                score,
                coeff_id: ids[2],
                anchor,
            });
        }
    }
    candidates.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    Ok(candidates)
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let intersection =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
    let area = |v: [f32; 4]| (v[2] - v[0]) * (v[3] - v[1]);
    intersection / (area(a) + area(b) - intersection)
}

struct PrototypeMask<'a> {
    proto: &'a Tensor,
    coeff: [f32; 32],
    xs: Range<usize>,
    ys: Range<usize>,
}

impl<'a> PrototypeMask<'a> {
    fn new(proto: &'a Tensor, coeff: &Tensor, det: Detection) -> Self {
        let [left, top, right, bottom] = det.xyxy.map(|v| v * 0.25);
        let range = |lo: f32, hi: f32| {
            let start = (libm::ceilf(lo) as usize).min(proto.side);
            // An unordered upper bound never rejects a pixel (x >= NaN is false).
            let end = if hi.is_nan() {
                proto.side
            } else {
                (libm::ceilf(hi) as usize).min(proto.side)
            };
            start..end.max(start)
        };
        Self {
            proto,
            coeff: core::array::from_fn(|c| coeff.values[c * coeff.side * coeff.side + det.anchor]),
            xs: range(left, right),
            ys: range(top, bottom),
        }
    }

    fn sample(&self, x: usize, y: usize) -> f32 {
        if !self.xs.contains(&x) || !self.ys.contains(&y) {
            return 0.;
        }
        let n = self.proto.side;
        let at = y * n + x;
        let mut sum = 0.;
        for (plane, &weight) in self.proto.values.chunks_exact(n * n).zip(&self.coeff) {
            sum += weight * plane[at];
        }
        sum
    }

    fn materialize(&self, out: &mut [f32]) {
        let n = self.proto.side;
        out.fill(0.);
        for (plane, &weight) in self.proto.values.chunks_exact(n * n).zip(&self.coeff) {
            for y in self.ys.clone() {
                let start = y * n + self.xs.start;
                let span = start..start + self.xs.len();
                for (dst, &p) in out[span.clone()].iter_mut().zip(&plane[span]) {
                    *dst += weight * p;
                }
            }
        }
    }
}

// Bilinear half-pixel sampling, align_corners=false with fourfold upsampling.
fn inside(n: usize, x: usize, y: usize, sample: impl Fn(usize, usize) -> f32) -> bool {
    let position = |i: usize| ((i as f32 + 0.5) * 0.25 - 0.5).clamp(0., (n - 1) as f32);
    let (cx, cy) = (position(x), position(y));
    let (x0, y0) = (cx as usize, cy as usize);
    let (x1, y1) = ((x0 + 1).min(n - 1), (y0 + 1).min(n - 1));
    let (dx, dy) = (cx - x0 as f32, cy - y0 as f32);
    let row0 = (1. - dx) * sample(x0, y0) + dx * sample(x1, y0);
    let row1 = (1. - dx) * sample(x0, y1) + dx * sample(x1, y1);
    (1. - dy) * row0 + dy * row1 > 0.
}

pub(super) fn write(
    io: &mut impl ModelIo,
    bank: &[Option<Tensor>],
    heads: &[u32],
    proto: &Tensor,
    side: usize,
    points: &[[u32; 2]],
) -> Result<(), Error> {
    if proto.channels != 32 || proto.side != side / 4 {
        return Err(Error::Shape);
    }
    io.phase(c"proposals");
    let candidates = proposals(bank, heads, side)?;
    io.phase(c"point_masks");
    let mut kept: Vec<Detection> = Vec::new();
    kept.try_reserve_exact(candidates.len().min(300))
        .map_err(|_| Error::Memory)?;
    let mut logits = filled(proto.side * proto.side, 0.)?;
    let mut mask = filled(side * side, 0u8)?;
    let mut matched = filled(points.len(), false)?;
    let mut remaining = points.len();
    let mask_offset = |index: usize| index as u64 * (side * side) as u64;
    for det in candidates {
        if kept.iter().any(|old| iou(old.xyxy, det.xyxy) > 0.7) {
            continue;
        }
        let candidate = PrototypeMask::new(proto, tensor(bank, det.coeff_id)?, det);
        // A point needs only four prototype values. A dense set of prompts
        // can amortize a complete projection even before the first match.
        let eager = remaining > logits.len() / 4;
        if eager {
            candidate.materialize(&mut logits);
        }
        let mut rendered = false;
        for (i, &[x, y]) in points.iter().enumerate() {
            if matched[i] {
                continue;
            }
            let (x, y) = (x as usize, y as usize);
            let hit = if rendered {
                mask[y * side + x] != 0
            } else if eager {
                inside(proto.side, x, y, |ix, iy| logits[iy * proto.side + ix])
            } else {
                inside(proto.side, x, y, |ix, iy| candidate.sample(ix, iy))
            };
            if !hit {
                continue;
            }
            if !rendered {
                if !eager {
                    candidate.materialize(&mut logits);
                }
                for (j, pixel) in mask.iter_mut().enumerate() {
                    *pixel = inside(proto.side, j % side, j / side, |x, y| {
                        logits[y * proto.side + x]
                    }) as u8;
                }
                rendered = true;
            }
            io.write(2, mask_offset(i), &mask)?;
            matched[i] = true;
            remaining -= 1;
        }
        if remaining == 0 {
            return Ok(());
        }
        kept.push(det);
        if kept.len() == 300 {
            break;
        }
    }
    mask.fill(0);
    for (i, found) in matched.into_iter().enumerate() {
        if !found {
            io.write(2, mask_offset(i), &mask)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_probes_preserve_dense_channel_and_crop_order() {
        let mut proto = Tensor::new(32, 5).unwrap();
        let mut coeff = Tensor::new(32, 2).unwrap();
        for (i, x) in proto.values.iter_mut().enumerate() {
            *x = ((i * 71 % 43) as f32 - 22.) / 13.;
        }
        for (i, x) in coeff.values.iter_mut().enumerate() {
            *x = ((i * 29 % 17) as f32 - 8.) / 7.;
        }
        for box_xy in [
            [-3., -5., 26., 21.],
            [0.25, 3.9, 12.0, 16.01],
            [2., 3., 1., -1.],
            [24., 24., 28., 28.],
        ] {
            let det = Detection {
                xyxy: box_xy,
                score: 1.,
                coeff_id: 0,
                anchor: 3,
            };
            let mask = PrototypeMask::new(&proto, &coeff, det);
            let mut dense = [0.; 25];
            mask.materialize(&mut dense);
            let [left, top, right, bottom] = box_xy.map(|v| v * 0.25);
            for (i, &v) in dense.iter().enumerate() {
                let (x, y) = (i % 5, i / 5);
                let mut reference = 0.0_f32;
                if x as f32 >= left && y as f32 >= top && (x as f32) < right && (y as f32) < bottom
                {
                    for c in 0..32 {
                        reference += coeff.values[c * 4 + 3] * proto.values[c * 25 + i];
                    }
                }
                assert_eq!(reference.to_bits(), v.to_bits());
                assert_eq!(reference.to_bits(), mask.sample(x, y).to_bits());
            }
            for y in 0..20 {
                for x in 0..20 {
                    assert_eq!(
                        inside(5, x, y, |x, y| mask.sample(x, y)),
                        inside(5, x, y, |x, y| dense[y * 5 + x])
                    );
                }
            }
        }
    }
}
