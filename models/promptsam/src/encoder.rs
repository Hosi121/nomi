use super::{
    Error, ModelIo, Result,
    layers::{Features, Model, attend, cubic, cubic_axis},
};

fn axis(i: usize, from: usize, to: usize) -> (usize, usize, f32) {
    let p = ((i as f32 + 0.5) * (from as f32 / to as f32) - 0.5).max(0.);
    let first = (p as usize).min(from - 1);
    (first, (first + 1).min(from - 1), p - first as f32)
}

fn patches(rgb: &[u8], w: usize, h: usize, side: usize) -> Result<Features> {
    let grid = side / 16;
    let mut output = Features::zeros(768, grid * grid)?;
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    for y in 0..side {
        let (y0, y1, ty) = axis(y, h, side);
        for x in 0..side {
            let (x0, x1, tx) = axis(x, w, side);
            let token = y / 16 * grid + x / 16;
            for c in 0..3 {
                let px = |iy, ix| f32::from(rgb[(iy * w + ix) * 3 + c]) / 255.;
                let top = px(y0, x0) * (1. - tx) + px(y0, x1) * tx;
                let bottom = px(y1, x0) * (1. - tx) + px(y1, x1) * tx;
                let value = (top * (1. - ty) + bottom * ty - mean[c]) / std[c];
                let ch = (c * 16 + y % 16) * 16 + x % 16;
                output.values[ch * output.positions + token] = value;
            }
        }
    }
    Ok(output)
}

pub fn encode(
    model: &mut Model<'_, impl ModelIo>,
    rgb: &[u8],
    w: usize,
    h: usize,
    side: usize,
    width: usize,
) -> Result<Features> {
    let grid = side / 16;
    model.io.phase(c"embedding");
    let mut image = model.linear(&patches(rgb, w, h, side)?, width)?;
    let pos = model.floats(14 * 14 * width)?;
    for y in 0..grid {
        let cy = cubic_axis(y, 14, grid);
        for x in 0..grid {
            let cx = cubic_axis(x, 14, grid);
            for c in 0..width {
                image.values[c * image.positions + y * grid + x] +=
                    cubic(&cx, &cy, |iy, ix| pos[(iy * 14 + ix) * width + c]);
            }
        }
    }
    drop(pos);
    for _ in 0..12 {
        model.io.phase(c"projection");
        let mut x = image.copy()?;
        model.norm(&mut x, 1e-6)?;
        let fused = model.linear(&x, 3 * width)?;
        drop(x);
        let chunk = width * image.positions;
        let mut parts = fused.values.chunks_exact(chunk);
        let (q, k, v) = (
            parts.next().ok_or(Error::Shape)?,
            parts.next().ok_or(Error::Shape)?,
            parts.next().ok_or(Error::Shape)?,
        );
        model.io.phase(c"attention");
        let attn = attend(
            model.io.planes(),
            [q, k, v],
            image.positions,
            image.positions,
            width,
            width / 64,
        )?;
        drop(fused);
        model.io.phase(c"projection");
        image.add(&model.linear(&attn, width)?)?;
        drop(attn);
        model.io.phase(c"feed_forward");
        let mut x = image.copy()?;
        model.norm(&mut x, 1e-6)?;
        image.add(&model.mlp(&x, 4 * width, width, 1)?)?;
    }
    model.io.phase(c"neck");
    let mut neck = model.conv(&image, 256, None, false)?;
    model.norm(&mut neck, 1e-6)?;
    let mut output = model.conv(&neck, 256, Some(grid), false)?;
    model.norm(&mut output, 1e-6)?;
    Ok(output)
}
