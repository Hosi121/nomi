use super::{
    ModelIo, Result, Vec, filled,
    layers::{Features, Model, attend, cubic, cubic_axis},
};

#[derive(Clone, Copy)]
/// Prompt coordinate in the original RGB image. Labels follow EfficientSAM's
/// convention: 1 foreground, 0 untyped position, 2/3 the opposing box corners.
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub label: i32,
}
pub const PAD: Point = Point {
    x: -1.,
    y: -1.,
    label: -1,
};

pub struct Prompts {
    gaussian: Vec<f32>,
    labels: Vec<f32>,
    output_tokens: Vec<f32>,
    dense: Features,
    grid: usize,
}

// The two halves are sine and cosine of the same bank of 128 Gaussian features.
fn position(x: f32, y: f32, gaussian: &[f32], output: &mut Features, token: usize) {
    let (x, y) = (2. * x - 1., 2. * y - 1.);
    for i in 0..128 {
        let angle = (x * gaussian[i] + y * gaussian[128 + i]) * core::f32::consts::TAU;
        output.values[i * output.positions + token] = libm::sinf(angle);
        output.values[(128 + i) * output.positions + token] = libm::cosf(angle);
    }
}

impl Prompts {
    pub fn load(model: &mut Model<'_, impl ModelIo>, grid: usize) -> Result<Self> {
        let gaussian = model.floats(256)?;
        let labels = model.floats(4 * 256)?;
        let output_tokens = model.floats(5 * 256)?;
        let mut dense = Features::zeros(256, grid * grid)?;
        for y in 0..grid {
            for x in 0..grid {
                position(
                    (x as f32 + 0.5) / grid as f32,
                    (y as f32 + 0.5) / grid as f32,
                    &gaussian,
                    &mut dense,
                    y * grid + x,
                );
            }
        }
        Ok(Self {
            gaussian,
            labels,
            output_tokens,
            dense,
            grid,
        })
    }

    fn tokens(&self, points: &[Point; 6], w: usize, h: usize) -> Result<Features> {
        let side = (self.grid * 16) as f32;
        let mut tokens = Features::zeros(256, 11)?;
        for i in 0..5 {
            for c in 0..256 {
                tokens.values[c * 11 + i] = self.output_tokens[i * 256 + c];
            }
        }
        for (i, point) in points.iter().enumerate() {
            let p = 5 + i;
            let rescale = |value: f32, n| {
                if value < 0. {
                    -1.
                } else {
                    value * side / n as f32
                }
            };
            position(
                (rescale(point.x, w) + 0.5) / side,
                (rescale(point.y, h) + 0.5) / side,
                &self.gaussian,
                &mut tokens,
                p,
            );
            // Upstream label 0 gets position features only. Labels -1, 1, 2 and 3
            // have trained padding, foreground, top-left and bottom-right vectors.
            let index = match point.label {
                -1 => Some(0),
                1 => Some(1),
                2 => Some(2),
                3 => Some(3),
                _ => None,
            };
            if let Some(index) = index {
                for c in 0..256 {
                    tokens.values[c * 11 + p] += self.labels[index * 256 + c];
                }
            }
        }
        Ok(tokens)
    }
}

fn project_attention(
    model: &mut Model<'_, impl ModelIo>,
    q: &Features,
    k: &Features,
    v: &Features,
    width: usize,
) -> Result<Features> {
    let q = model.linear(q, width)?;
    let k = model.linear(k, width)?;
    let v = model.linear(v, width)?;
    let out = attend(
        model.io.planes(),
        [&q.values, &k.values, &v.values],
        q.positions,
        k.positions,
        width,
        8,
    )?;
    drop((q, k, v));
    model.linear(&out, 256)
}

fn upscale(
    model: &mut Model<'_, impl ModelIo>,
    x: &Features,
    grid: usize,
    channels: usize,
    norm: bool,
) -> Result<Features> {
    let mut out = model.linear(x, channels * 4)?;
    let side = grid * 2;
    out.channels = channels;
    out.positions = side * side;
    // The four output phases of each channel are consecutive. Permute one
    // channel at a time and reuse the projection allocation for the result.
    let mut phases = filled(out.positions, 0f32)?;
    for dest in out.values.chunks_exact_mut(out.positions) {
        phases.copy_from_slice(dest);
        for (y, row) in dest.chunks_exact_mut(side).enumerate() {
            for (x, pixel) in row.iter_mut().enumerate() {
                let phase = (y % 2) * 2 + x % 2;
                *pixel = phases[phase * grid * grid + (y / 2) * grid + x / 2];
            }
        }
    }
    if norm {
        model.group_norm(&mut out)?;
    }
    out.gelu();
    Ok(out)
}

pub struct Masks {
    pub scores: [f32; 3],
    pub low: Features,
}

pub fn decode(
    model: &mut Model<'_, impl ModelIo>,
    prompts: &Prompts,
    image: &Features,
    points: &[Point; 6],
    w: usize,
    h: usize,
) -> Result<Masks> {
    let pe = prompts.tokens(points, w, h)?;
    let mut queries = pe.copy()?;
    let mut keys = image.copy()?;
    for layer in 0..2 {
        if layer != 0 {
            queries.add(&pe)?;
        }
        queries.add(&project_attention(
            model, &queries, &queries, &queries, 256,
        )?)?;
        model.norm(&mut queries, 1e-5)?;
        let k = keys.plus(&prompts.dense)?;
        queries.add(&project_attention(
            model,
            &queries.plus(&pe)?,
            &k,
            &keys,
            128,
        )?)?;
        model.norm(&mut queries, 1e-5)?;
        queries.add(&model.mlp(&queries, 2048, 256, 1)?)?;
        model.norm(&mut queries, 1e-5)?;
        keys.add(&project_attention(
            model,
            &k,
            &queries.plus(&pe)?,
            &queries,
            128,
        )?)?;
        model.norm(&mut keys, 1e-5)?;
    }
    queries.add(&project_attention(
        model,
        &queries.plus(&pe)?,
        &keys.plus(&prompts.dense)?,
        &keys,
        128,
    )?)?;
    model.norm(&mut queries, 1e-5)?;
    let features = upscale(model, &keys, prompts.grid, 64, true)?;
    drop(keys);
    let pixels = upscale(model, &features, prompts.grid * 2, 32, false)?;
    drop(features);
    let mut low = Features::zeros(3, pixels.positions)?;
    for i in 0..3 {
        let vector = model.mlp(&queries.token(i + 2)?, 256, 32, 2)?;
        let dest = &mut low.values[i * pixels.positions..(i + 1) * pixels.positions];
        for (&weight, channel) in vector
            .values
            .iter()
            .zip(pixels.values.chunks_exact(pixels.positions))
        {
            for (result, &v) in dest.iter_mut().zip(channel) {
                *result += weight * v;
            }
        }
    }
    let iou = model.mlp(&queries.token(0)?, 256, 4, 2)?;
    Ok(Masks {
        scores: [iou.values[1], iou.values[2], iou.values[3]],
        low,
    })
}

impl Masks {
    pub fn write(
        &self,
        io: &mut impl ModelIo,
        offset: u64,
        grid: usize,
        w: usize,
        h: usize,
    ) -> Result<()> {
        io.write(2, offset, bytemuck::cast_slice(&self.scores))?;
        let bytes = (w * h).div_ceil(8);
        let mut packed = filled(bytes, 0u8)?;
        let low = grid * 4;
        let mut xs = filled(w, [(0usize, 0f32); 4])?;
        for (x, wx) in xs.iter_mut().enumerate() {
            *wx = cubic_axis(x, low, w);
        }
        for (c, logits) in self.low.values.chunks_exact(low * low).enumerate() {
            packed.fill(0);
            for y in 0..h {
                let wy = cubic_axis(y, low, h);
                for (x, wx) in xs.iter().enumerate() {
                    let v = cubic(wx, &wy, |iy, ix| logits[iy * low + ix]);
                    if v >= 0. {
                        let i = y * w + x;
                        packed[i / 8] |= 1 << (i % 8);
                    }
                }
            }
            io.write(2, offset + 12 + c as u64 * bytes as u64, &packed)?;
        }
        Ok(())
    }
}
