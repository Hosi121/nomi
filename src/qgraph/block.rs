//! Geometry shared by directly projected, aligned sixteen-channel convolutions.
use crate::{conv::Conv2d, quant::Rounding};

/// One already-validated output-channel block. Weights are tap-major with
/// sixteen adjacent output lanes. Depthwise blocks have one tap per kernel cell.
pub struct ConvBlock<'a> {
    pub(super) spec: Conv2d,
    pub(super) first_row: usize,
    pub(super) base: usize,
    pub input: &'a [i8],
    pub energy_cache: &'a core::cell::OnceCell<u32>,
    /// Input-energy threshold from these immutable filters. Pointwise records
    /// use separate weight signs, so mixed-sign inputs require twice the energy budget.
    pub energy_limit: Option<u32>,
    pub range_cache: &'a RangeCache,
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
    pub lut: Option<super::Lookup<'a>>,
}

/// Fused pointwise projection over full-resolution NHWC inputs. Each view
/// contains the same number of pixels and can have its own channel count.
pub struct JoinedBlock<'a> {
    pub range_cache: &'a RangeCache,
    pub sources: &'a [&'a [i8]],
    pub input_channels: &'a [usize],
    pub output_channels: usize,
    pub base: usize,
    pub channels: ChannelBlock<'a>,
}

/// Small filters whose flattened input and output channels were padded by the compiler.
pub struct GatheredBlock<'a> {
    pub(super) spec: Conv2d,
    pub(super) first_channel: usize,
    pub(super) first_row: usize,
    pub(super) input: &'a [i8],
    pub(super) padded: usize,
    pub channels: ChannelBlock<'a>,
}

/// A run of 3×3 windows whose aligned vector loads fit every source row.
pub struct SmallStrip<'a> {
    pub input: &'a [i8],
    pub offset: usize,
    pub pitch: usize,
    pub step: usize,
}

type PatchVisitor<'a> = dyn FnMut(&[i8], &mut [i8]) + 'a;
pub type RgbStrip<'a> = SmallStrip<'a>;
type SmallVisitor<'a> = dyn FnMut(SmallStrip<'_>, usize, usize, &mut [i8]) -> bool + 'a;

// The three source rows of an interior 3x3 patch have a fixed byte width.
// Trailing padded taps retain the zeros set when the patch was allocated.
fn gather_rows<const BYTES: usize>(
    input: &[i8],
    pitch: usize,
    step: usize,
    cells: &mut [i8],
    channels: usize,
    patch: &mut [i8],
    visit: &mut PatchVisitor<'_>,
) {
    for (x, cell) in cells.chunks_exact_mut(channels).enumerate() {
        let start = x * step;
        for r in 0..3 {
            patch[r * BYTES..][..BYTES].copy_from_slice(&input[r * pitch + start..][..BYTES]);
        }
        visit(patch, cell);
    }
}

/// A contiguous NHWC input band and the live output lanes of a padded 1×1 filter block.
pub struct PointwiseBand<'a, 'b> {
    pub input: &'a [i8],
    pub output: &'b mut [i8],
    pub input_channels: usize,
    pub output_stride: usize,
    pub lanes: usize,
}

impl GatheredBlock<'_> {
    /// Offer a contiguous input band and a possibly strided output block for
    /// pointwise filters. The last pixel ends at its final live channel.
    pub fn pointwise_band<'a, 'b>(&'a self, out: &'b mut [i8]) -> Option<PointwiseBand<'a, 'b>> {
        let i = self.spec.input();
        let oc = self.spec.output().channels;
        if self.spec.kernel != [1, 1]
            || self.spec.padding != [0, 0]
            || self.spec.stride != [1, 1]
            || !i.channels.is_multiple_of(16)
            || out.is_empty()
            || !out.len().is_multiple_of(oc)
        {
            return None;
        }
        let lanes = (oc - self.first_channel).min(16);
        if !oc.is_multiple_of(8) || !matches!(lanes, 8 | 16) {
            return None;
        }
        let pixels = out.len() / oc;
        let start = self.first_row * i.width * i.channels;
        let input = self
            .input
            .get(start..)?
            .get(..pixels.checked_mul(i.channels)?)?;
        let dest = &mut out[self.first_channel..][..(pixels - 1) * oc + lanes];
        if !(input.as_ptr() as usize).is_multiple_of(16)
            || !(dest.as_ptr() as usize).is_multiple_of(8)
        {
            return None;
        }
        Some(PointwiseBand {
            input,
            output: dest,
            input_channels: i.channels,
            output_stride: oc,
            lanes,
        })
    }

    /// Visit aligned, zero-padded inputs and their exact output-channel slices.
    pub fn visit_patches(&self, out: &mut [i8], visit: impl FnMut(&[i8], &mut [i8])) {
        self.visit_with_rgb(out, |_, _| false, visit);
    }

    /// An RGB strip contains full 3×3 windows producing sixteen channels.
    /// The complete input starts on a vector boundary, and both aligned
    /// 16-byte loads covering each row of every window stay inside the input.
    pub fn visit_with_rgb(
        &self,
        out: &mut [i8],
        mut rgb: impl FnMut(RgbStrip<'_>, &mut [i8]) -> bool,
        mut visit: impl FnMut(&[i8], &mut [i8]),
    ) {
        self.visit_with_strips(
            out,
            |strip, ic, cells| ic == 3 && rgb(strip, cells),
            &mut visit,
        );
    }

    /// Offer direct interior strips for 3→16, 8→16 and 16→8 filters.
    /// The channel count selects the exact load and store width.
    pub fn visit_with_strips(
        &self,
        out: &mut [i8],
        mut direct: impl FnMut(SmallStrip<'_>, usize, &mut [i8]) -> bool,
        mut visit: impl FnMut(&[i8], &mut [i8]),
    ) {
        self.visit_rows(
            out,
            &mut |strip, ic, stride, cells| {
                stride == (if ic == 16 { 8 } else { 16 }) && direct(strip, ic, cells)
            },
            &mut visit,
        );
    }

    /// Like `visit_with_strips`, with the output pixel stride in bytes. Each
    /// RGB strip writes sixteen channels per pixel even when the image has more.
    pub fn visit_with_strided_strips(
        &self,
        out: &mut [i8],
        mut direct: impl FnMut(SmallStrip<'_>, usize, usize, &mut [i8]) -> bool,
        mut visit: impl FnMut(&[i8], &mut [i8]),
    ) {
        self.visit_rows(out, &mut direct, &mut visit);
    }

    // Keep a single copy of the clipping and gather logic for both the
    // portable accumulator and the native projection fallback.
    #[inline(never)]
    fn visit_rows(
        &self,
        out: &mut [i8],
        direct: &mut SmallVisitor<'_>,
        visit: &mut PatchVisitor<'_>,
    ) {
        let i = self.spec.input();
        let o = self.spec.output();
        let first = self.first_channel;
        let end = (first + 16).min(o.channels);
        let visit = &mut |patch: &[i8], cell: &mut [i8]| visit(patch, &mut cell[first..end]);
        let [kh, kw] = self.spec.kernel;
        let [sy, sx] = self.spec.stride;
        let [py, px] = self.spec.padding;
        if [kh, kw] == [1, 1]
            && [sy, sx] == [1, 1]
            && [py, px] == [0, 0]
            && i.channels.is_multiple_of(16)
            && (self.input.as_ptr() as usize).is_multiple_of(16)
        {
            let start = self.first_row * i.width * i.channels;
            for (pixel, cell) in self.input[start..]
                .chunks_exact(i.channels)
                .zip(out.chunks_exact_mut(o.channels))
            {
                visit(pixel, cell);
            }
            return;
        }
        let taps = kh * kw * i.channels;
        let mut work = super::Aligned([0; 144]);
        let fast_rows = kh == 3
            && kw == 3
            && i.width >= kw
            && i.height >= kh
            && matches!(i.channels, 3 | 8 | 16);
        let inner_start = px.div_ceil(sx).min(o.width);
        let inner_end = if fast_rows {
            ((i.width + px - kw) / sx + 1).min(o.width)
        } else {
            0
        };
        let pitch = i.width * i.channels;
        for (local_y, dest) in out.chunks_exact_mut(o.width * o.channels).enumerate() {
            let y = self.first_row + local_y;
            let ky0 = py.saturating_sub(y * sy).min(kh);
            let ky1 = (i.height + py).saturating_sub(y * sy).min(kh);
            let mut col = 0;
            while col < o.width {
                if ky0 == 0 && ky1 == 3 && col == inner_start && col < inner_end {
                    let start = (y * sy - py) * pitch + (col * sx - px) * i.channels;
                    let input = &self.input[start..];
                    let cells = &mut dest[col * o.channels..inner_end * o.channels];
                    let step = if inner_end - col > 1 {
                        sx * i.channels
                    } else {
                        0
                    };
                    let lanes = end - first;
                    if ((i.channels == 3 && o.channels.is_multiple_of(16) && lanes == 16)
                        || matches!((i.channels, o.channels), (8, 16) | (16, 8)))
                        && self.input.as_ptr() as usize & 15 == 0
                        && (cells.as_ptr() as usize).is_multiple_of(lanes)
                    {
                        // The final logical row is in bounds by construction.
                        // Check the rounded-down second vector separately.
                        let last = start + 2 * pitch + (inner_end - col - 1) * step;
                        let bytes = if i.channels == 16 { 48 } else { 32 };
                        let last_output = cells.len() - o.channels + end;
                        if self.input.len() - (last & !15) >= bytes
                            && direct(
                                SmallStrip {
                                    input: self.input,
                                    offset: start,
                                    pitch,
                                    step,
                                },
                                i.channels,
                                o.channels,
                                &mut cells[first..last_output],
                            )
                        {
                            col = inner_end;
                            continue;
                        }
                    }
                    let patch = &mut work.0[..self.padded];
                    match kw * i.channels {
                        9 => gather_rows::<9>(input, pitch, step, cells, o.channels, patch, visit),
                        24 => {
                            gather_rows::<24>(input, pitch, step, cells, o.channels, patch, visit)
                        }
                        48 => {
                            gather_rows::<48>(input, pitch, step, cells, o.channels, patch, visit)
                        }
                        _ => unreachable!(),
                    }
                    col = inner_end;
                    continue;
                }
                let kx0 = px.saturating_sub(col * sx).min(kw);
                let kx1 = (i.width + px).saturating_sub(col * sx).min(kw);
                if ky0 != 0 || ky1 != kh || kx0 != 0 || kx1 != kw {
                    work.0[..taps].fill(0);
                }
                if kx1 > kx0 {
                    for ky in ky0..ky1 {
                        let n = (kx1 - kx0) * i.channels;
                        let start =
                            ((y * sy + ky - py) * i.width + col * sx + kx0 - px) * i.channels;
                        let dst = (ky * kw + kx0) * i.channels;
                        work.0[dst..dst + n].copy_from_slice(&self.input[start..start + n]);
                    }
                }
                visit(
                    &work.0[..self.padded],
                    &mut dest[col * o.channels..][..o.channels],
                );
                col += 1;
            }
        }
    }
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

    /// The complete input rows intersecting this output band, including its halo.
    pub fn input_band(&self, output_bytes: usize) -> &[i8] {
        let i = self.spec.input();
        let o = self.spec.output();
        let rows = output_bytes / (o.width * o.channels);
        if rows == 0 {
            return &self.input[..0];
        }
        let stride = self.spec.stride[0];
        let pad = self.spec.padding[0];
        let first = (self.first_row * stride).saturating_sub(pad).min(i.height);
        let end = ((self.first_row + rows - 1) * stride)
            .saturating_add(self.spec.kernel[0])
            .saturating_sub(pad)
            .min(i.height);
        &self.input[first * i.width * i.channels..end * i.width * i.channels]
    }

    /// Filter height, width, and NHWC input channels.
    pub fn filter_geometry(&self) -> [usize; 3] {
        [
            self.spec.kernel[0],
            self.spec.kernel[1],
            self.spec.input().channels,
        ]
    }

    /// PIE loads require an aligned channel block at every visited pixel.
    /// Very large padding can create completely empty windows. The general
    /// convolution path handles those and any short or unaligned channel block.
    pub fn supports_aligned_strips(&self, output: &[i8]) -> bool {
        let i = self.spec.input();
        let o = self.spec.output();
        let [kh, kw] = self.spec.kernel;
        let [py, px] = self.spec.padding;
        let input_alignment = if !self.is_depthwise()
            && [kh, kw] == [1, 1]
            && self.spec.stride == [1, 1]
            && [py, px] == [0, 0]
            && i.channels % 16 == 8
        {
            8
        } else {
            16
        };
        i.channels.is_multiple_of(input_alignment)
            && (self.input.as_ptr() as usize).is_multiple_of(input_alignment)
            && o.channels.is_multiple_of(16)
            && i.height >= kh
            && i.width >= kw
            && py < kh
            && px < kw
            && (self.channels.weights.as_ptr() as usize | output.as_ptr() as usize) & 15 == 0
    }

    /// Visit all destination pixels in order. Each callback writes the first
    /// 16 lanes at each output stride. Returns false before visiting an
    /// unsupported shape or destination.
    pub fn visit_strips(
        &self,
        output: &mut [i8],
        mut visit: impl FnMut(ConvStrip<'_>, &mut [i8]),
    ) -> bool {
        let shape = self.spec.output();
        let row_bytes = shape.width * shape.channels;
        let rows = output.len() / row_bytes;
        if !self.supports_aligned_strips(output)
            || !output.len().is_multiple_of(row_bytes)
            || rows > shape.height.saturating_sub(self.first_row)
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
        if [kh, kw] == [1, 1] && [sy, sx] == [1, 1] && [py, px] == [0, 0] && rows != 0 {
            let pixels = rows * o.width;
            let start = self.first_row * i.width * i.channels + input_offset;
            visit(
                ConvStrip {
                    input: &self.input[start..][..(pixels - 1) * i.channels + read_channels],
                    weights: self.channels.weights,
                    pixels,
                    rows: 1,
                    columns: 1,
                    input_channels: i.channels,
                    input_row_stride: i.width * i.channels,
                    weight_row_stride: weight_tap,
                    input_pixel_stride: i.channels,
                    output_pixel_stride: o.channels,
                },
                &mut output[self.base..][..(pixels - 1) * o.channels + 16],
            );
            return true;
        }
        let interior_end = ((i.width + px - kw) / sx + 1).min(o.width);
        let interior_start = px.div_ceil(sx);
        for local_y in 0..rows {
            let y = self.first_row + local_y;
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
                let output_start = (local_y * o.width + x) * o.channels + self.base;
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

/// Extrema per input channel modulo 16. Including zero in each interval
/// covers clipped filters and every prefix before the QACC spill.
#[derive(Default)]
#[repr(C, align(16))]
pub struct LaneBounds {
    pub low: [i8; 16],
    pub high: [i8; 16],
}

/// Shared only by output blocks of the current immutable operator input.
pub type RangeCache = core::cell::OnceCell<LaneBounds>;

/// Pack rounded biases only when every partial sum of a full or clipped
/// receptive field fits in the S3's signed 20-bit lanes. The half-unit folds
/// nearest-half-up into the final arithmetic shift.
pub fn pack_s3_bias(weights: &[i8], bias: &[i32; 16], shift: u8) -> Option<[u32; 16]> {
    if shift > 19 || !weights.len().is_multiple_of(16) {
        return None;
    }
    let (initial, packed) = rounded_bias(bias, shift)?;
    let mut budget = initial.map(|v| (524287 - v.abs()) / 128);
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

/// Return the initial signed sums and their packed 20-bit memory layout.
pub fn rounded_bias(bias: &[i32; 16], shift: u8) -> Option<([i32; 16], [u32; 16])> {
    if shift > 19 {
        return None;
    }
    let half = (1i32 << shift) / 2;
    let mut values = [0i32; 16];
    let mut packed = [0u32; 16];
    for (i, &b) in bias.iter().enumerate() {
        let initial = b.checked_add(half)?;
        if !(-524287..=524287).contains(&initial) {
            return None;
        }
        values[i] = initial;
        let bits = initial as u32 & 0xfffff;
        let offset = (i % 8) * 20;
        let word = (i / 8) * 8 + offset / 32;
        packed[word] |= bits << (offset % 32);
        if offset % 32 > 12 {
            packed[word + 1] |= bits >> (32 - offset % 32);
        }
    }
    Some((values, packed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Image;

    #[test]
    fn direct_strips_match_individual_patches_and_keep_aligned_loads_inside_the_image() {
        let input =
            super::super::Aligned(core::array::from_fn::<_, { 19 * 21 * 16 }, _>(|i| i as i8));
        for (ic, oc, first_channel) in [(3, 16, 0), (3, 32, 0), (3, 32, 16), (8, 16, 0), (16, 8, 0)]
        {
            for width in 3..=21 {
                for stride in [1, 2, 3] {
                    let image = Image {
                        channels: ic,
                        height: 19,
                        width,
                    };
                    let spec = Conv2d::new(image, oc, [3, 3], [stride; 2], [1; 2], 1).unwrap();
                    let block = GatheredBlock {
                        first_channel,
                        first_row: 0,
                        spec,
                        input: &input.0[..image.elements().unwrap()],
                        padded: (9 * ic).next_multiple_of(16),
                        channels: ChannelBlock {
                            weights: &[],
                            bias: &[0; 16],
                            shifts: &[0; 16],
                            rounding: Rounding::HalfUp,
                            lut: None,
                        },
                    };
                    let mut expected = super::super::Aligned([71i8; 19 * 21 * 32]);
                    let mut actual = expected;
                    let len = spec.output().elements().unwrap();
                    let sum = |x: &[i8]| x.iter().fold(0i8, |s, &v| s.wrapping_add(v));
                    block.visit_patches(&mut expected.0[..len], |patch, out| out.fill(sum(patch)));
                    block.visit_with_strided_strips(
                        &mut actual.0[..len],
                        |run, channels, pitch, cells| {
                            assert_eq!((channels, pitch), (ic, oc));
                            for (pixel, out) in cells.chunks_mut(oc).enumerate() {
                                let mut value = 0i8;
                                for row in 0..3 {
                                    let offset = run.offset + pixel * run.step + row * run.pitch;
                                    assert!(
                                        (offset & !15) + if ic == 16 { 48 } else { 32 }
                                            <= run.input.len()
                                    );
                                    value = value
                                        .wrapping_add(sum(&run.input[offset..offset + 3 * ic]));
                                }
                                out[..oc.min(16)].fill(value);
                            }
                            true
                        },
                        |patch, out| out.fill(sum(patch)),
                    );
                    assert_eq!(expected.0[..len], actual.0[..len]);
                }
            }
        }
    }

    #[test]
    fn pointwise_tail_stops_at_the_last_live_lane_of_a_band() {
        let image = Image {
            channels: 32,
            height: 4,
            width: 3,
        };
        let input = super::super::Aligned([1; 4 * 3 * 32]);
        let spec = Conv2d::new(image, 24, [1, 1], [1, 1], [0, 0], 1).unwrap();
        let mut dest = super::super::Aligned([77; 3 * 24]);
        for first in [0, 16] {
            let block = GatheredBlock {
                spec,
                first_channel: first,
                first_row: 2,
                input: &input.0,
                padded: 32,
                channels: ChannelBlock {
                    weights: &[],
                    bias: &[0; 16],
                    shifts: &[0; 16],
                    rounding: Rounding::HalfUp,
                    lut: None,
                },
            };
            let band = block.pointwise_band(&mut dest.0).unwrap();
            assert_eq!(band.input.as_ptr(), input.0[2 * 3 * 32..].as_ptr());
            assert_eq!(band.input.len(), 3 * 32);
            assert_eq!(band.lanes, if first == 0 { 16 } else { 8 });
            assert_eq!(band.output.len(), 2 * 24 + band.lanes);
            for pixel in band.output.chunks_mut(band.output_stride) {
                pixel[..band.lanes].fill(first as i8);
            }
        }
        for pixel in dest.0.chunks_exact(24) {
            assert_eq!(&pixel[..16], &[0; 16]);
            assert_eq!(&pixel[16..], &[16; 8]);
        }
    }

    #[test]
    fn gathered_patches_match_clipped_nhwc_rows_and_zero_tails() {
        let input: [i8; 5 * 11 * 16] = core::array::from_fn(|i| (i * 37 + 19) as i8);
        for ic in [1, 3, 8, 16] {
            for (width, stride, pad) in [(2, 1, 1), (7, 1, 0), (11, 2, 1), (5, 2, 4)] {
                let shape = Image {
                    channels: ic,
                    height: 5,
                    width,
                };
                let spec = Conv2d::new(shape, 7, [3, 3], [stride; 2], [pad; 2], 1).unwrap();
                let block = GatheredBlock {
                    first_channel: 0,
                    first_row: 0,
                    spec,
                    input: &input[..shape.elements().unwrap()],
                    padded: (9 * ic).next_multiple_of(16),
                    channels: ChannelBlock {
                        weights: &[],
                        bias: &[0; 16],
                        shifts: &[0; 16],
                        rounding: Rounding::HalfUp,
                        lut: None,
                    },
                };
                let o = spec.output();
                let mut output = [0; 5 * 11 * 7];
                let mut pixel = 0;
                block.visit_patches(&mut output[..o.elements().unwrap()], |patch, cell| {
                    assert_eq!(cell.len(), o.channels);
                    for (tap, &actual) in patch.iter().enumerate() {
                        let y = (pixel / o.width) * stride + tap / ic / 3;
                        let x = (pixel % o.width) * stride + tap / ic % 3;
                        let expected = if tap < 9 * ic
                            && (pad..pad + 5).contains(&y)
                            && (pad..pad + width).contains(&x)
                        {
                            input[((y - pad) * width + x - pad) * ic + tap % ic]
                        } else {
                            0
                        };
                        assert_eq!(actual, expected);
                    }
                    pixel += 1;
                });
                assert_eq!(pixel, o.width * o.height);
            }
        }
    }
}
