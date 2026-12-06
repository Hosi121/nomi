//! Portable mixed-width integer kernels. Arena offsets and lengths are bytes.
use super::{Rounding, product};
use crate::{
    Error, Image,
    conv::Conv2d,
    graph::{Span, separate},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Operand {
    Tensor(Span),
    Constant(Span),
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum WideOp {
    Requant {
        src: Span,
        dst: Span,
        input16: bool,
        output16: bool,
        shift: i8,
    },
    Lookup {
        src: Span,
        dst: Span,
        table: Span,
    },
    Conv {
        src: Span,
        dst: Span,
        filter: Span,
        bias: Span,
        shifts: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        pad: [u32; 2],
        groups: u32,
        relu: bool,
        weight8: bool,
        activation8: bool,
        dilation: u32,
    },
    Binary {
        left: Span,
        right: Operand,
        dst: Span,
        kind: Binary,
        factor: f32,
    },
    Average {
        src: Span,
        dst: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        factor: f32,
    },
}

#[inline]
fn sample(data: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([data[2 * i], data[2 * i + 1]])
}
pub(super) fn shifted(value: i64, shift: i8, round: Rounding) -> i16 {
    if shift <= 0 {
        return ((value.clamp(-32768, 32767) as i32) << (-i16::from(shift)).min(16))
            .clamp(-32768, 32767) as i16;
    }
    let bits = shift as u32;
    if bits > 63 {
        return 0;
    }
    let floor = value >> bits;
    let half = 1u64 << (bits - 1);
    let rem = value as u64 & ((1u64 << bits) - 1);
    (floor
        + i64::from(rem > half || (rem == half && (round == Rounding::HalfUp || floor & 1 != 0))))
    .clamp(-32768, 32767) as i16
}
pub(super) fn round_f32(value: f32, round: Rounding) -> i16 {
    (match round {
        Rounding::HalfUp => libm::floorf(value + 0.5),
        Rounding::HalfEven => libm::rintf(value),
    }) as i16
}

impl WideOp {
    pub(super) fn execute(
        self,
        data: &[u8],
        round: Rounding,
        arena: &mut [i8],
    ) -> Result<(), Error> {
        let arena = bytemuck::cast_slice_mut::<i8, u8>(arena);
        match self {
            Self::Requant {
                src,
                dst,
                input16,
                output16,
                shift,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                let iw = 1 + usize::from(input16);
                let ow = 1 + usize::from(output16);
                if !input.len().is_multiple_of(iw)
                    || !out.len().is_multiple_of(ow)
                    || input.len() / iw != out.len() / ow
                {
                    return Err(Error::Length);
                }
                for (i, o) in out.chunks_exact_mut(ow).enumerate() {
                    let v = if input16 {
                        sample(input, i)
                    } else {
                        i16::from(input[i] as i8)
                    };
                    let v = shifted(i64::from(v), shift, round);
                    if output16 {
                        o.copy_from_slice(&v.to_le_bytes());
                    } else {
                        o[0] = v.clamp(-128, 127) as u8;
                    }
                }
            }
            Self::Lookup { src, dst, table } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                let table = table.read(data)?;
                let intervals = (table.len() / 2).checked_sub(1).ok_or(Error::Length)?;
                if !intervals.is_power_of_two()
                    || intervals > 65536
                    || !table.len().is_multiple_of(2)
                    || input.len() != out.len()
                    || !out.len().is_multiple_of(2)
                {
                    return Err(Error::Length);
                }
                let step = 65536 / intervals;
                for (i, o) in out.chunks_exact_mut(2).enumerate() {
                    let v = usize::from((sample(input, i) as u16) ^ 0x8000);
                    let whole = v / step;
                    let rem = v % step;
                    let index = whole
                        + usize::from(
                            rem * 2 > step
                                || (rem * 2 == step
                                    && (round == Rounding::HalfUp || whole % 2 == 1)),
                        );
                    o.copy_from_slice(&table[index * 2..][..2]);
                }
            }
            Self::Binary {
                left,
                right,
                dst,
                kind,
                factor,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let a = sources.get(left)?;
                let b = match right {
                    Operand::Tensor(s) => sources.get(s)?,
                    Operand::Constant(s) => s.read(data)?,
                };
                if b.is_empty()
                    || !b.len().is_multiple_of(2)
                    || !a.len().is_multiple_of(b.len())
                    || a.len() != out.len()
                    || !factor.is_finite()
                {
                    return Err(Error::Length);
                }
                for (i, o) in out.chunks_exact_mut(2).enumerate() {
                    let x = sample(a, i);
                    let y = sample(b, i % (b.len() / 2));
                    let v = match kind {
                        Binary::Add => x.saturating_add(y),
                        Binary::Sub => x.saturating_sub(y),
                        Binary::Mul => {
                            round_f32((i32::from(x) * i32::from(y)) as f32 * factor, round)
                        }
                        Binary::Div => round_f32(f32::from(x) * (factor / f32::from(y)), round),
                    };
                    o.copy_from_slice(&v.to_le_bytes());
                }
            }
            Self::Average {
                src,
                dst,
                hwc,
                kernel,
                stride,
                factor,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let [kh, kw] = kernel.map(|v| v as usize);
                let [sy, sx] = stride.map(|v| v as usize);
                if kh == 0
                    || kw == 0
                    || sy == 0
                    || sx == 0
                    || kh > h
                    || kw > w
                    || !factor.is_finite()
                    || product(&[h, w, c, 2])? != input.len()
                {
                    return Err(Error::InvalidShape);
                }
                let ow = (w - kw) / sx + 1;
                let oh = (h - kh) / sy + 1;
                if product(&[oh, ow, c, 2])? != out.len() {
                    return Err(Error::Length);
                }
                for (i, o) in out.chunks_exact_mut(2).enumerate() {
                    let pos = i / c;
                    let first = ((pos / ow * sy) * w + pos % ow * sx) * c + i % c;
                    let mut sum = 0i64;
                    for y in 0..kh {
                        for x in 0..kw {
                            sum += i64::from(sample(input, first + (y * w + x) * c));
                        }
                    }
                    o.copy_from_slice(&round_f32(sum as f32 * factor, round).to_le_bytes());
                }
            }
            Self::Conv {
                src,
                dst,
                filter,
                bias,
                shifts,
                hwc,
                kernel,
                stride,
                pad,
                groups,
                relu,
                weight8,
                activation8,
                dilation,
            } => {
                let (sources, out) = separate(arena, dst)?;
                let input = sources.get(src)?;
                let weights = filter.read(data)?;
                let biases = bias.read(data)?;
                let shifts = shifts.read(data)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let groups = groups as usize;
                let oc = shifts.len();
                let kernel = kernel.map(|v| v as usize);
                let stride = stride.map(|v| v as usize);
                let pad = pad.map(|v| v as usize);
                let dilation = dilation as usize;
                if dilation == 0 || kernel.contains(&0) {
                    return Err(Error::InvalidShape);
                }
                let kw = (kernel[1] - 1)
                    .checked_mul(dilation)
                    .and_then(|v| v.checked_add(1))
                    .ok_or(Error::SizeOverflow)?;
                let aw = if activation8 { 1 } else { 2 };
                let spec = Conv2d::new(
                    Image {
                        height: h,
                        width: w,
                        channels: c,
                    },
                    oc,
                    [kernel[0], kw],
                    stride,
                    pad,
                    groups,
                )?;
                let ww = if weight8 { 1 } else { 2 };
                let taps = product(&[kernel[0], kernel[1], c / groups])?;
                if product(&[oc, taps, ww])? != weights.len()
                    || product(&[oc, 8])? != biases.len()
                    || product(&[h, w, c, aw])? != input.len()
                    || product(&[spec.output().elements()?, aw])? != out.len()
                {
                    return Err(Error::Length);
                }
                let ic = c / groups;

                // Validate the accumulator bound once per filter, including untrusted packs.
                let radius = i64::try_from(taps)
                    .ok()
                    .and_then(|n| n.checked_mul(if weight8 { 1 << 22 } else { 1 << 30 }))
                    .ok_or(Error::SizeOverflow)?;
                for (ch, raw) in biases.chunks_exact(8).enumerate() {
                    let bias = i64::from_le_bytes(raw.try_into().unwrap());
                    if bias.checked_sub(radius).is_none() || bias.checked_add(radius).is_none() {
                        return Err(Error::InvalidQuantization);
                    }
                    let group = ch / (oc / groups);
                    let ow = spec.output().width;
                    let filter = &weights[ch * taps * ww..][..taps * ww];
                    for (p, pixel) in out.chunks_exact_mut(oc * aw).enumerate() {
                        let mut sum = bias;
                        let y = p / ow * stride[0];
                        let x = p % ow * stride[1];
                        for ky in 0..kernel[0] {
                            let iy = (y + ky).wrapping_sub(pad[0]);
                            if iy >= h {
                                continue;
                            }
                            for kx in 0..kernel[1] {
                                let ix = (x + kx * dilation).wrapping_sub(pad[1]);
                                if ix >= w {
                                    continue;
                                }
                                let base = (iy * w + ix) * c + group * ic;
                                let tap = (ky * kernel[1] + kx) * ic;
                                for k in 0..ic {
                                    let v = if weight8 {
                                        i16::from(filter[tap + k] as i8)
                                    } else {
                                        sample(filter, tap + k)
                                    };
                                    sum += i64::from(if activation8 {
                                        i16::from(input[base + k] as i8)
                                    } else {
                                        sample(input, base + k)
                                    }) * i64::from(v);
                                }
                            }
                        }
                        let v = shifted(sum, shifts[ch] as i8, round);
                        let v = if relu { v.max(0) } else { v };
                        if activation8 {
                            pixel[ch] = v.clamp(-128, 127) as u8;
                        } else {
                            pixel[2 * ch..][..2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_shifts_cover_negative_ties_extreme_shifts_and_saturation() {
        let cases = [
            (-3, 1, -1, -2),
            (-5, 1, -2, -2),
            (5, 1, 3, 2),
            (i64::MIN, 63, -1, -1),
            (i64::MIN, 64, 0, 0),
            (1 << 62, 63, 1, 0),
            (i64::MAX, 63, 1, 1),
            (2, -127, i16::MAX, i16::MAX),
            (-1, -128, i16::MIN, i16::MIN),
        ];
        for (v, shift, up, even) in cases {
            assert_eq!(shifted(v, shift, Rounding::HalfUp), up);
            assert_eq!(shifted(v, shift, Rounding::HalfEven), even);
        }
    }

    #[test]
    fn little_endian_samples_round_across_byte_boundaries_in_an_unaligned_arena() {
        let op = WideOp::Requant {
            src: Span { start: 1, len: 6 },
            dst: Span { start: 8, len: 3 },
            input16: true,
            output16: false,
            shift: 8,
        };
        let mut arena = [0i8; 11];
        for (dst, v) in arena[1..7].chunks_exact_mut(2).zip([-384i16, 384, 32767]) {
            dst.copy_from_slice(bytemuck::cast_slice(&v.to_le_bytes()));
        }
        op.execute(&[], Rounding::HalfEven, &mut arena).unwrap();
        assert_eq!(&arena[8..], &[-2, 2, 127]);
        op.execute(&[], Rounding::HalfUp, &mut arena).unwrap();
        assert_eq!(&arena[8..], &[-1, 2, 127]);
    }
}
