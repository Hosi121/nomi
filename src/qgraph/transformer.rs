//! Quantized normalization and rotary embeddings for transformer blocks.
use super::wide::{round_f32, shifted};
use crate::{
    Error,
    graph::{Span, separate},
    quant::Rounding,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum TransformerOp {
    LayerNorm {
        src: Span,
        dst: Span,
        gain: Span,
        bias: Span,
        wide: bool,
        input_scale: f32,
        gain_scale: f32,
        bias_scale: f32,
        epsilon: f32,
    },
    Rotary {
        src: Span,
        dst: Span,
        cos: Span,
        sin: Span,
        width: u32,
        shift: i8,
    },
}

fn load(data: &[u8], i: usize, wide: bool) -> i32 {
    if wide {
        i32::from(i16::from_le_bytes([data[2 * i], data[2 * i + 1]]))
    } else {
        i32::from(data[i] as i8)
    }
}

impl TransformerOp {
    pub(super) fn execute(
        self,
        bank: &[u8],
        round: Rounding,
        arena: &mut [i8],
    ) -> Result<(), Error> {
        match self {
            Self::LayerNorm {
                src,
                dst,
                gain,
                bias,
                wide,
                input_scale,
                gain_scale,
                bias_scale,
                epsilon,
            } => {
                let (inputs, out) = separate(bytemuck::cast_slice_mut::<i8, u8>(arena), dst)?;
                let x = inputs.get(src)?;
                let a = gain.read(bank)?;
                let b = bias.read(bank)?;
                let bytes = 1 + usize::from(wide);
                let n = a.len() / bytes;
                if n == 0
                    || n > 65535
                    || a.len() != n * bytes
                    || a.len() != b.len()
                    || !x.len().is_multiple_of(a.len())
                    || x.len() != out.len()
                    || !(epsilon >= 0. && epsilon.is_finite())
                    || !input_scale.is_finite()
                    || !gain_scale.is_finite()
                    || !bias_scale.is_finite()
                {
                    return Err(Error::InvalidShape);
                }
                let inv = 1. / n as f32;
                for (row, y) in x
                    .chunks_exact(n * bytes)
                    .zip(out.chunks_exact_mut(n * bytes))
                {
                    let mut sum = 0i64;
                    let mut squares = 0i64;
                    for j in 0..n {
                        let v = i64::from(load(row, j, wide));
                        sum += v;
                        squares += v * v;
                    }
                    let mean = sum as f32 * inv;
                    let var = (n as i64 * squares - sum * sum) as f32 * (inv * inv);
                    let norm = (1. / libm::sqrtf(var * (input_scale * input_scale) + epsilon))
                        * input_scale;
                    for (j, o) in y.chunks_exact_mut(bytes).enumerate() {
                        let v = ((load(row, j, wide) as f32 - mean) * norm)
                            * (load(a, j, wide) as f32 * gain_scale)
                            + load(b, j, wide) as f32 * bias_scale;
                        if wide {
                            o.copy_from_slice(&round_f32(v, round).to_le_bytes());
                        } else {
                            o[0] = round.to_i8(v) as u8;
                        }
                    }
                }
            }
            Self::Rotary {
                src,
                dst,
                cos,
                sin,
                width,
                shift,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let c = cos.read(bank)?;
                let s = sin.read(bank)?;
                let width = width as usize;
                if width == 0
                    || !width.is_multiple_of(2)
                    || c.is_empty()
                    || !c.len().is_multiple_of(width)
                    || s.len() != c.len()
                    || x.len() != out.len()
                    || !x.len().is_multiple_of(c.len())
                {
                    return Err(Error::InvalidShape);
                }
                let half = width / 2;
                let rows = c.len() / width;
                for (i, (row, y)) in x
                    .chunks_exact(width)
                    .zip(out.chunks_exact_mut(width))
                    .enumerate()
                {
                    for j in 0..half {
                        let idx = (i % rows) * half + j;
                        let (cs, sn) =
                            (i64::from(load(c, idx, true)), i64::from(load(s, idx, true)));
                        let (lo, hi) = (i64::from(row[j]), i64::from(row[j + half]));
                        y[j] = shifted(lo * cs - hi * sn, shift, round).clamp(-128, 127) as i8;
                        y[j + half] =
                            shifted(lo * sn + hi * cs, shift, round).clamp(-128, 127) as i8;
                    }
                }
            }
        }
        Ok(())
    }
}
