//! FastSAM-s uses the YOLOv8 distributional box head and 32 mask prototypes.
use super::{Error, ModelIo, Tensor, Vec, filled, tensor};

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
    candidates
        .try_reserve_exact((side / 8).pow(2) * 2)
        .map_err(|_| Error::Memory)?;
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

fn materialize(proto: &Tensor, coeff: &Tensor, det: Detection, out: &mut [f32]) {
    let n = proto.side;
    let [left, top, right, bottom] = det.xyxy.map(|v| v * 0.25);
    out.fill(0.);
    for (channel, src) in proto.values.chunks_exact(n * n).enumerate() {
        let value = coeff.values[channel * coeff.side * coeff.side + det.anchor];
        for (dst, &p) in out.iter_mut().zip(src) {
            *dst += value * p;
        }
    }
    for (index, pixel) in out.iter_mut().enumerate() {
        let x = (index % n) as f32;
        let y = (index / n) as f32;
        if x < left || y < top || x >= right || y >= bottom {
            *pixel = 0.;
        }
    }
}

// Bilinear half-pixel sampling, align_corners=false with fourfold upsampling.
fn inside(values: &[f32], n: usize, x: usize, y: usize) -> bool {
    let position = |i: usize| ((i as f32 + 0.5) * 0.25 - 0.5).clamp(0., (n - 1) as f32);
    let (cx, cy) = (position(x), position(y));
    let (x0, y0) = (cx as usize, cy as usize);
    let (x1, y1) = ((x0 + 1).min(n - 1), (y0 + 1).min(n - 1));
    let (dx, dy) = (cx - x0 as f32, cy - y0 as f32);
    let row0 = (1. - dx) * values[y0 * n + x0] + dx * values[y0 * n + x1];
    let row1 = (1. - dx) * values[y1 * n + x0] + dx * values[y1 * n + x1];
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
    let candidates = proposals(bank, heads, side)?;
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
        materialize(proto, tensor(bank, det.coeff_id)?, det, &mut logits);
        let mut rendered = false;
        for (i, &[x, y]) in points.iter().enumerate() {
            if matched[i] || !inside(&logits, proto.side, x as usize, y as usize) {
                continue;
            }
            if !rendered {
                for (j, pixel) in mask.iter_mut().enumerate() {
                    *pixel = inside(&logits, proto.side, j % side, j / side) as u8;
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
