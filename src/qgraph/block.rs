//! Geometry shared by directly projected, aligned sixteen-channel convolutions.
use crate::{conv::Conv2d, quant::Rounding};

/// One already-validated output-channel block. Weights are tap-major with
/// sixteen adjacent output lanes. Depthwise blocks have one tap per kernel cell.
pub struct ConvBlock<'a> {
    pub(super) spec: Conv2d,
    pub(super) base: usize,
    pub(super) input: &'a [i8],
    pub channels: ChannelBlock<'a>,
}

/// Parameters for sixteen output channels. Each tap contributes a row of
/// sixteen weights in lane order.
#[derive(Clone, Copy)]
pub struct ChannelBlock<'a> {
    pub weights: &'a [i8],
    pub bias: &'a [i32; 16],
    pub shifts: &'a [i8; 16],
    pub rounding: Rounding,
    pub lut: Option<&'a [u8; 256]>,
}

/// Fused pointwise projection over full-resolution NHWC inputs. Each view
/// contains the same number of pixels and can have its own channel count.
pub struct JoinedBlock<'a> {
    pub sources: &'a [&'a [i8]],
    pub input_channels: &'a [usize],
    pub output_channels: usize,
    pub base: usize,
    pub channels: ChannelBlock<'a>,
}

/// A horizontal run whose pixels see the same clipped filter rectangle.
/// Strides are bytes. Slices include only the span up to the last accessible
/// lane. A depthwise tap reads 16 channels at an input pixel.
pub struct ConvStrip<'a> {
    pub input: &'a [i8],
    pub weights: &'a [i8],
    pub pixels: usize,
    pub rows: usize,
    pub columns: usize,
    pub input_channels: usize,
    pub input_row_stride: usize,
    pub weight_row_stride: usize,
    pub input_pixel_stride: usize,
    pub output_pixel_stride: usize,
}

impl ConvBlock<'_> {
    pub fn is_depthwise(&self) -> bool {
        self.spec.groups != 1
    }

    /// PIE loads require an aligned channel block at every visited pixel.
    /// Very large padding can create completely empty windows. The general
    /// convolution path handles those and any short or unaligned channel block.
    pub fn supports_aligned_strips(&self, output: &[i8]) -> bool {
        let i = self.spec.input();
        let o = self.spec.output();
        let [kh, kw] = self.spec.kernel;
        let [py, px] = self.spec.padding;
        i.channels.is_multiple_of(16)
            && o.channels.is_multiple_of(16)
            && i.height >= kh
            && i.width >= kw
            && py < kh
            && px < kw
            && (self.input.as_ptr() as usize
                | self.channels.weights.as_ptr() as usize
                | output.as_ptr() as usize)
                & 15
                == 0
    }

    /// Visit all destination pixels in order. Each callback writes the first
    /// 16 lanes at each output stride. Returns false before visiting an
    /// unsupported shape or destination.
    pub fn visit_strips(
        &self,
        output: &mut [i8],
        mut visit: impl FnMut(ConvStrip<'_>, &mut [i8]),
    ) -> bool {
        if !self.supports_aligned_strips(output)
            || self.spec.output().elements() != Ok(output.len())
        {
            return false;
        }
        let i = self.spec.input();
        let o = self.spec.output();
        let [kh, kw] = self.spec.kernel;
        let [sy, sx] = self.spec.stride;
        let [py, px] = self.spec.padding;
        let depthwise = self.is_depthwise();
        let weight_tap = if depthwise { 16 } else { 16 * i.channels };
        let input_offset = if depthwise { self.base } else { 0 };
        let read_channels = if depthwise { 16 } else { i.channels };
        let interior_end = ((i.width + px - kw) / sx + 1).min(o.width);
        let interior_start = px.div_ceil(sx);
        for y in 0..o.height {
            let top = y * sy;
            let ky = py.saturating_sub(top);
            let rows = (i.height + py - top).min(kh) - ky;
            let mut x = 0;
            while x < o.width {
                let left = x * sx;
                let kx = px.saturating_sub(left);
                let columns = (i.width + px - left).min(kw) - kx;
                let pixels = if (interior_start..interior_end).contains(&x) {
                    interior_end - x
                } else {
                    1
                };
                let input_start =
                    ((top + ky - py) * i.width + left + kx - px) * i.channels + input_offset;
                let weight_start = (ky * kw + kx) * weight_tap;
                let output_start = (y * o.width + x) * o.channels + self.base;
                // Avoid multiplying an unconstrained stride for a singleton run.
                let pixel_stride = if pixels > 1 { sx * i.channels } else { 0 };
                let input_len = (rows - 1) * i.width * i.channels
                    + (columns - 1) * i.channels
                    + (pixels - 1) * pixel_stride
                    + read_channels;
                let weight_len = ((rows - 1) * kw + columns) * weight_tap;
                let out_len = (pixels - 1) * o.channels + 16;
                visit(
                    ConvStrip {
                        input: &self.input[input_start..][..input_len],
                        weights: &self.channels.weights[weight_start..][..weight_len],
                        pixels,
                        rows,
                        columns,
                        input_channels: i.channels,
                        input_row_stride: i.width * i.channels,
                        weight_row_stride: kw * weight_tap,
                        input_pixel_stride: pixel_stride,
                        output_pixel_stride: o.channels,
                    },
                    &mut output[output_start..][..out_len],
                );
                x += pixels;
            }
        }
        true
    }
}

/// Pack rounded biases only when every partial sum of a full or clipped
/// receptive field fits in the S3's signed 20-bit lanes. The half-unit folds
/// nearest-half-up into the final arithmetic shift.
pub fn pack_s3_bias(weights: &[i8], bias: &[i32; 16], shift: u8) -> Option<[u32; 16]> {
    if shift > 19 || !weights.len().is_multiple_of(16) {
        return None;
    }
    let half = (1i32 << shift) / 2;
    let mut budget = [0i32; 16];
    let mut packed = [0u32; 16];
    for (i, &b) in bias.iter().enumerate() {
        let initial = b.checked_add(half)?;
        if !(-524287..=524287).contains(&initial) {
            return None;
        }
        budget[i] = (524287 - initial.abs()) / 128;
        let bits = initial as u32 & 0xfffff;
        let offset = (i % 8) * 20;
        let word = (i / 8) * 8 + offset / 32;
        packed[word] |= bits << (offset % 32);
        if offset % 32 > 12 {
            packed[word + 1] |= bits >> (32 - offset % 32);
        }
    }
    for tap in weights.chunks_exact(16) {
        for (left, &w) in budget.iter_mut().zip(tap) {
            *left -= i32::from(w.unsigned_abs());
            if *left < 0 {
                return None;
            }
        }
    }
    Some(packed)
}
