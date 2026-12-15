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

// The packed Q, K and V matrices each store consecutive output-channel rows.
// Only one head's projections and scores need to be live together.
fn attention_by_head(model: &mut Model<'_, impl ModelIo>, image: &Features) -> Result<Features> {
    const HEAD: usize = 64;
    let width = image.channels;
    let n = image.positions;
    let mut normalized = image.copy()?;
    model.norm(&mut normalized, 1e-6)?;
    let bias = model.floats(width * 3)?;
    let start = model.position;
    let mut out = Features::zeros(width, n)?;
    let mut qkv = Features::zeros(3 * HEAD, n)?;
    model.io.phase(c"attention");
    for first in (0..width).step_by(HEAD) {
        for (i, dst) in qkv.values.chunks_exact_mut(HEAD * n).enumerate() {
            let row = i * width + first;
            model.position = start + (row * width * size_of::<f32>()) as u64;
            model.convolve_rows(&normalized, None, &bias[row..row + HEAD], dst)?;
        }
        let (q, kv) = qkv.values.split_at(HEAD * n);
        let (k, v) = kv.split_at(HEAD * n);
        let head = attend(model.io.planes(), [q, k, v], n, n, HEAD, 1)?;
        out.values[first * n..][..HEAD * n].copy_from_slice(&head.values);
    }
    // The final head read ends at the end of the original fused projection.
    Ok(out)
}

fn self_attention(model: &mut Model<'_, impl ModelIo>, image: &Features) -> Result<Features> {
    let width = image.channels;
    let n = image.positions;
    if image.values.len() * 3 * size_of::<f32>() > model.io.external_ram_bytes() / 2 {
        return attention_by_head(model, image);
    }
    let mut x = image.copy()?;
    model.norm(&mut x, 1e-6)?;
    let fused = model.linear(&x, 3 * width)?;
    drop(x);
    let (q, kv) = fused.values.split_at(width * n);
    let (k, v) = kv.split_at(width * n);
    model.io.phase(c"attention");
    attend(model.io.planes(), [q, k, v], n, n, width, width / 64)
}

// The normalization and both feed-forward maps are independent per image token.
// Retain the original channel reduction order even when only a token strip fits.
fn feed_forward(model: &mut Model<'_, impl ModelIo>, image: &mut Features) -> Result<()> {
    let width = image.channels;
    let ram = model.io.external_ram_bytes() / size_of::<f32>();
    let available = ram.saturating_sub(image.values.len()) / (5 * width);
    if available == 0 {
        return Err(Error::Memory);
    }
    let strips = image.positions.div_ceil(available);
    let tile = image.positions.div_ceil(strips);
    let weights_at = model.position;
    for first in (0..image.positions).step_by(tile) {
        let n = tile.min(image.positions - first);
        let mut x = Features::zeros(width, n)?;
        if n == image.positions {
            x.values.copy_from_slice(&image.values);
        } else {
            for (dst, src) in x
                .values
                .chunks_exact_mut(n)
                .zip(image.values.chunks_exact(image.positions))
            {
                dst.copy_from_slice(&src[first..first + n]);
            }
        }
        model.position = weights_at;
        model.norm(&mut x, 1e-6)?;
        let mut hidden = model.linear(&x, 4 * width)?;
        hidden.gelu(model.io.planes());
        // Reuse the normalized input for the contraction once the expansion has consumed it.
        model.conv_into(&hidden, None, true, &mut x)?;
        if n == image.positions {
            image.add(&x)?;
        } else {
            for (dst, src) in image
                .values
                .chunks_exact_mut(image.positions)
                .zip(x.values.chunks_exact(n))
            {
                for (value, &residual) in dst[first..first + n].iter_mut().zip(src) {
                    *value += residual;
                }
            }
        }
    }
    Ok(())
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
        let attn = self_attention(model, &image)?;
        model.io.phase(c"projection");
        image.add(&model.linear(&attn, width)?)?;
        drop(attn);
        model.io.phase(c"feed_forward");
        feed_forward(model, &mut image)?;
    }
    model.io.phase(c"neck");
    let mut neck = model.conv(&image, 256, None, false)?;
    model.norm(&mut neck, 1e-6)?;
    let mut output = model.conv(&neck, 256, Some(grid), false)?;
    model.norm(&mut output, 1e-6)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    struct Weights {
        values: Vec<f32>,
        budget: usize,
    }

    impl ModelIo for Weights {
        fn len(&mut self, _file: u32) -> core::result::Result<u64, Error> {
            Ok((self.values.len() * size_of::<f32>()) as u64)
        }

        fn read(&mut self, file: u32, offset: u64, dst: &mut [u8]) -> Result<()> {
            assert_eq!(file, 0);
            let bytes = bytemuck::cast_slice(&self.values);
            dst.copy_from_slice(&bytes[offset as usize..][..dst.len()]);
            Ok(())
        }

        fn write(&mut self, _file: u32, _offset: u64, _src: &[u8]) -> Result<()> {
            Err(Error::Io)
        }

        fn external_ram_bytes(&self) -> usize {
            self.budget
        }
    }

    #[test]
    fn split_heads_and_uneven_token_strips_match_resident_operations() {
        let width = 128;
        let tokens = 13;
        // Two heads, and three feed-forward tiles of five, five and three tokens.
        let constrained = (width * tokens + 5 * width * 5) * size_of::<f32>();
        // Trigger head splitting separately: Q/K/V must exceed half of this budget.
        let qkv_budget = width * tokens * 4 * size_of::<f32>();
        let samples = |n| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * 17 % 31) as f32 - 15.) / 128.)
                .collect()
        };
        let norm_qkv = 2 * width + 3 * width * (1 + width);
        let norm_mlp = 2 * width + 4 * width * (1 + width) + width * (1 + 4 * width);
        let mut image = Features::zeros(width, tokens).unwrap();
        image.values.copy_from_slice(&samples(width * tokens));
        let run = |head_budget, mlp_budget| {
            let mut io = Weights {
                values: samples(norm_qkv + norm_mlp),
                budget: head_budget,
            };
            let end = io.len(0).unwrap();
            let mut model = Model::new(&mut io, 0, end).unwrap();
            let mut out = self_attention(&mut model, &image).unwrap();
            assert_eq!(model.position, (norm_qkv * 4) as u64);
            model.io.budget = mlp_budget;
            feed_forward(&mut model, &mut out).unwrap();
            assert_eq!(model.position, end);
            out
        };
        let full = run(usize::MAX, usize::MAX);
        let tiled = run(qkv_budget, constrained);
        assert!(
            full.values
                .iter()
                .zip(tiled.values.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
