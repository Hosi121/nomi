//! Geometry shared by directly projected, aligned sixteen-channel convolutions.
use crate::{conv::Conv2d, quant::Rounding};

/// One already-validated output-channel block. Weights are tap-major with
/// 16 lanes or a final 8-lane tail. Depthwise blocks have one tap per kernel cell.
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

/// Parameters for up to sixteen output channels. Each tap contributes a row
/// of sixteen weights, or eight in the final block of a partial convolution.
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

/// A run of windows whose aligned vector loads stay in the input allocation.
pub struct SmallStrip<'a> {
    pub input: &'a [i8],
    pub offset: usize,
    pub pitch: usize,
    pub step: usize,
}

type PatchVisitor<'a> = dyn FnMut(&[i8], &mut [i8]) + 'a;
pub type RgbStrip<'a> = SmallStrip<'a>;
type SmallVisitor<'a> = dyn FnMut(SmallStrip<'_>, usize, usize, &mut [i8]) -> bool + 'a;

/// Maximum aligned patch in bytes, covering a 3×3 window through 65 channels.
pub const PATCH_CAPACITY: usize = (3usize * 3 * 65).next_multiple_of(16);

// Source rows of an interior patch have a fixed byte width.
// Trailing padded taps retain the zeros set when the patch was allocated.
#[inline(never)]
fn gather_rows<const BYTES: usize, const ROWS: usize>(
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
        for r in 0..ROWS {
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
        self.pointwise_band_impl(out, false)
    }

    /// Also accept one- and two-channel rows, and four-byte stores for
    /// filters whose channel count is four modulo eight.
    pub fn pointwise_band_small<'a, 'b>(
        &'a self,
        out: &'b mut [i8],
    ) -> Option<PointwiseBand<'a, 'b>> {
        self.pointwise_band_impl(out, true)
    }

    fn pointwise_band_impl<'a, 'b>(
        &'a self,
        out: &'b mut [i8],
        small: bool,
    ) -> Option<PointwiseBand<'a, 'b>> {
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
        let align = match (oc % 8, lanes) {
            (0, 8 | 16) => 8,
            (4, 4 | 16) if small => 4,
            (_, 1 | 2) if small && oc == lanes => lanes,
            _ => return None,
        };
        let pixels = out.len() / oc;
        let start = self.first_row * i.width * i.channels;
        let input = self
            .input
            .get(start..)?
            .get(..pixels.checked_mul(i.channels)?)?;
        let dest = &mut out[self.first_channel..][..(pixels - 1) * oc + lanes];
        if !(input.as_ptr() as usize).is_multiple_of(16)
            || !(dest.as_ptr() as usize).is_multiple_of(align)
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
        self.visit_with_lane_strips(
            out,
            |strip, ic, stride, _, cells| {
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
        self.visit_with_lane_strips(
            out,
            |strip, ic, stride, _, cells| {
                (ic != 3 || stride.is_multiple_of(16)) && direct(strip, ic, stride, cells)
            },
            &mut visit,
        );
    }

    /// Visit a direct strip with the input channels, output byte stride and
    /// number of live output lanes. RGB blocks may end on eight lanes.
    /// Each destination ends just after its last live byte.
    pub fn visit_with_lane_strips(
        &self,
        out: &mut [i8],
        mut direct: impl FnMut(SmallStrip<'_>, usize, usize, usize, &mut [i8]) -> bool,
        mut visit: impl FnMut(&[i8], &mut [i8]),
    ) {
        self.visit_with_kernel_strips(
            out,
            |strip, [kh, kw, ic], stride, lanes, cells| {
                kh == 3
                    && kw == 3
                    && matches!(ic, 3 | 8 | 16)
                    && direct(strip, ic, stride, lanes, cells)
            },
            &mut visit,
        );
    }

    /// Also offer complete odd-pitch windows. The shape is [height, width,
    /// input channels]. Return false to gather the same pixels into patches.
    pub fn visit_with_kernel_strips(
        &self,
        out: &mut [i8],
        mut direct: impl FnMut(SmallStrip<'_>, [usize; 3], usize, usize, &mut [i8]) -> bool,
        mut visit: impl FnMut(&[i8], &mut [i8]),
    ) {
        let [kh, kw] = self.spec.kernel;
        self.visit_rows(
            out,
            &mut |strip, ic, stride, cells| {
                let lanes = (stride - self.first_channel).min(16);
                direct(strip, [kh, kw, ic], stride, lanes, cells)
            },
            &mut visit,
        );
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
        if self.padded <= 224 {
            self.gather::<224>(out, direct, visit);
        } else {
            self.gather::<PATCH_CAPACITY>(out, direct, visit);
        }
    }

    // Keep a large patch off the worker stack for smaller filters.
    #[inline(never)]
    fn gather<const N: usize>(
        &self,
        out: &mut [i8],
        direct: &mut SmallVisitor<'_>,
        visit: &mut PatchVisitor<'_>,
    ) {
        self.visit_bands(out, direct, visit, &mut super::Aligned([0; N]).0);
    }

    #[inline(never)]
    fn visit_bands(
        &self,
        out: &mut [i8],
        direct: &mut SmallVisitor<'_>,
        visit: &mut PatchVisitor<'_>,
        work: &mut [i8],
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
        let odd = matches!((kh, kw, i.channels), (7, 7, 3))
            || (matches!([kh, kw], [1, 1] | [3, 3])
                && i.channels > 16
                && matches!(i.channels % 16, 1 | 3));
        let fast_rows = i.width >= kw
            && i.height >= kh
            && (odd
                || matches!(
                    (kh, kw, i.channels),
                    (2, 2, 8 | 16) | (3, 3, 1 | 3 | 8 | 16 | 24)
                ));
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
                if ky0 == 0 && ky1 == kh && col == inner_start && col < inner_end {
                    let start = (y * sy - py) * pitch + (col * sx - px) * i.channels;
                    let input = &self.input[start..];
                    let cells = &mut dest[col * o.channels..inner_end * o.channels];
                    let step = if inner_end - col > 1 {
                        sx * i.channels
                    } else {
                        0
                    };
                    let lanes = end - first;
                    let direct_output = if odd {
                        matches!(lanes, 1 | 3 | 16)
                    } else {
                        let image = matches!(i.channels, 1 | 3)
                            && o.channels.is_multiple_of(8)
                            && matches!(lanes, 8 | 16);
                        let pair = matches!((i.channels, o.channels), (8, 16) | (16, 8));
                        let align = if o.channels % 16 == 8 { 8 } else { lanes };
                        (image || pair) && (cells.as_ptr() as usize).is_multiple_of(align)
                    };
                    if direct_output && self.input.as_ptr() as usize & 15 == 0 {
                        // The last row starts at the highest address. Each
                        // unaligned load uses two adjacent aligned vectors.
                        let last = start + (kh - 1) * pitch + (inner_end - col - 1) * step;
                        let bytes = if odd {
                            (kw * i.channels / 16 + 2) * 16
                        } else if i.channels == 16 {
                            kw * 16
                        } else {
                            32
                        };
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
                    if !odd || kh == 7 {
                        let patch = &mut work[..self.padded];
                        match kw * i.channels {
                            3 => gather_rows::<3, 3>(
                                input, pitch, step, cells, o.channels, patch, visit,
                            ),
                            9 => gather_rows::<9, 3>(
                                input, pitch, step, cells, o.channels, patch, visit,
                            ),
                            16 => gather_rows::<16, 2>(
                                input, pitch, step, cells, o.channels, patch, visit,
                            ),
                            32 => gather_rows::<32, 2>(
                                input, pitch, step, cells, o.channels, patch, visit,
                            ),
                            21 => gather_rows::<21, 7>(
                                input, pitch, step, cells, o.channels, patch, visit,
                            ),
                            24 => gather_rows::<24, 3>(
                                input, pitch, step, cells, o.channels, patch, visit,
                            ),
                            48 => gather_rows::<48, 3>(
                                input, pitch, step, cells, o.channels, patch, visit,
                            ),
                            72 => gather_rows::<72, 3>(
                                input, pitch, step, cells, o.channels, patch, visit,
                            ),
                            _ => unreachable!(),
                        }
                        col = inner_end;
                        continue;
                    }
                }
                let kx0 = px.saturating_sub(col * sx).min(kw);
                let kx1 = (i.width + px).saturating_sub(col * sx).min(kw);
                if ky0 != 0 || ky1 != kh || kx0 != 0 || kx1 != kw {
                    work[..taps].fill(0);
                }
                if kx1 > kx0 {
                    for ky in ky0..ky1 {
                        let n = (kx1 - kx0) * i.channels;
                        let start =
                            ((y * sy + ky - py) * i.width + col * sx + kx0 - px) * i.channels;
                        let dst = (ky * kw + kx0) * i.channels;
                        work[dst..dst + n].copy_from_slice(&self.input[start..start + n]);
                    }
                }
                visit(
                    &work[..self.padded],
                    &mut dest[col * o.channels..][..o.channels],
                );
                col += 1;
            }
        }
    }
}

/// A run whose pixels see the same clipped filter rectangle.
/// Strides are bytes. Slices include only the span up to the last accessible
/// lane. A depthwise tap reads only the live lanes at an input pixel.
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

/// Parallel strips with identical filter extents. Strides in bytes
/// connect the first pixels of consecutive strips.
#[derive(Clone, Copy)]
pub struct StripRows {
    pub count: usize,
    pub input_stride: usize,
    pub output_stride: usize,
}

impl StripRows {
    const ONE: Self = Self {
        count: 1,
        input_stride: 0,
        output_stride: 0,
    };
}

impl ConvBlock<'_> {
    pub fn is_depthwise(&self) -> bool {
        self.spec.groups != 1
    }

    /// Distance in bytes between consecutive output pixels.
    pub fn output_channels(&self) -> usize {
        self.spec.output().channels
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

    /// Eligible dense filters may end mid-vector without weight padding.
    pub fn supports_compact_patches(&self, out: &[i8]) -> bool {
        let o = self.spec.output();
        let taps = self.spec.weight_elements() / o.channels;
        let pitch = o.width * o.channels;
        !self.is_depthwise()
            && self.lanes() == 16
            && (16..=PATCH_CAPACITY).contains(&taps)
            && out.len().is_multiple_of(pitch)
            && out.len() / pitch <= o.height.saturating_sub(self.first_row)
    }

    /// Gather a compact dense filter's patch without adding zeros to the
    /// stored weights. Each input is 16-byte aligned but may end mid-vector.
    pub fn visit_compact_patches(
        &self,
        out: &mut [i8],
        visit: impl FnMut(&[i8], &mut [i8]),
    ) -> bool {
        self.visit_compact_strips(out, |_, _, _, _, _| false, visit)
    }

    /// Offer bounded interior runs of a compact filter before gathering
    /// individual patches. Each run owns sixteen output lanes per pixel.
    /// The weights end at the final tap and have no implicit lookahead.
    pub fn visit_compact_strips(
        &self,
        out: &mut [i8],
        direct: impl FnMut(SmallStrip<'_>, [usize; 3], usize, usize, &mut [i8]) -> bool,
        visit: impl FnMut(&[i8], &mut [i8]),
    ) -> bool {
        if !self.supports_compact_patches(out) {
            return false;
        }
        GatheredBlock {
            spec: self.spec,
            first_channel: self.base,
            first_row: self.first_row,
            input: self.input,
            padded: self.spec.weight_elements() / self.spec.output().channels,
            channels: self.channels,
        }
        .visit_with_kernel_strips(out, direct, visit);
        true
    }

    /// Check for dense filters with aligned input pixels, sixteen
    /// weights per tap and a possibly shorter output block.
    pub fn supports_padded_windows(&self) -> bool {
        let i = self.spec.input();
        let [kh, kw] = self.spec.kernel;
        let [py, px] = self.spec.padding;
        !self.is_depthwise()
            && i.channels.is_multiple_of(16)
            && self.channels.weights.len() / 16 == kh * kw * i.channels
            && (self.input.as_ptr() as usize | self.channels.weights.as_ptr() as usize) & 15 == 0
            && i.height >= kh
            && i.width >= kw
            && py < kh
            && px < kw
    }

    /// Write only the live output lanes of each window. The input and
    /// weights already consist of complete vectors, including clipped rows.
    pub fn visit_padded_windows(
        &self,
        out: &mut [i8],
        visit: impl FnMut(ConvStrip<'_>, &mut [i8]),
    ) -> bool {
        self.supports_padded_windows() && self.strips(out, 16, true, visit)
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
        visit: impl FnMut(ConvStrip<'_>, &mut [i8]),
    ) -> bool {
        self.supports_aligned_strips(output) && self.strips(output, 16, false, visit)
    }

    /// Like visit_strips, but group consecutive border pixels down
    /// a column. The visitor must honor both strides, with no ordering assumption.
    pub fn visit_batched_strips(
        &self,
        output: &mut [i8],
        visit: impl FnMut(ConvStrip<'_>, &mut [i8]),
    ) -> bool {
        self.supports_aligned_strips(output) && self.strips(output, 16, true, visit)
    }

    /// Like visit_batched_strips, combining full-width filter
    /// runs across output rows. Slices then extend through the last row's
    /// last live lane. Clipped border columns still form single strips.
    pub fn visit_strip_rows(
        &self,
        output: &mut [i8],
        visit: impl FnMut(ConvStrip<'_>, &mut [i8], StripRows),
    ) -> bool {
        self.supports_aligned_strips(output)
            && self.strip_source().strips(output, 16, true, true, visit)
    }

    /// Number of live activation and weight lanes per tap.
    pub fn lanes(&self) -> usize {
        (self.spec.output().channels - self.base).min(16)
    }

    /// Visit 8-byte aligned activations. The last argument gives the number
    /// of live lanes per tap (8 or 16), with no implicit padding. Respect
    /// both strides as in visit_batched_strips.
    pub fn visit_partial_strips(
        &self,
        output: &mut [i8],
        mut visit: impl FnMut(ConvStrip<'_>, &mut [i8], usize),
    ) -> bool {
        let lanes = self.lanes();
        self.supports_partial_strips(output)
            && self.strips(output, lanes, true, |strip, dst| visit(strip, dst, lanes))
    }

    /// Visit the same 8-byte aligned lanes as `visit_partial_strips`, combining
    /// runs across rows as in `visit_strip_rows`. Use `lanes()` for the last
    /// block's live input, weight and output bytes in a depthwise convolution.
    pub fn visit_partial_strip_rows(
        &self,
        output: &mut [i8],
        visit: impl FnMut(ConvStrip<'_>, &mut [i8], StripRows),
    ) -> bool {
        self.supports_partial_strips(output)
            && self
                .strip_source()
                .strips(output, self.lanes(), true, true, visit)
    }

    fn supports_partial_strips(&self, output: &[i8]) -> bool {
        let i = self.spec.input();
        let oc = self.spec.output().channels;
        let [kh, kw] = self.spec.kernel;
        let [py, px] = self.spec.padding;
        let lanes = self.lanes();
        oc % 16 == 8
            && i.channels.is_multiple_of(8)
            && (self.input.as_ptr() as usize | output.as_ptr() as usize) & 7 == 0
            && (self.channels.weights.as_ptr() as usize).is_multiple_of(lanes)
            && i.height >= kh
            && i.width >= kw
            && py < kh
            && px < kw
            && (self.is_depthwise() || ([kh, kw] == [1, 1] && self.spec.stride == [1, 1]))
    }

    fn strips(
        &self,
        output: &mut [i8],
        lanes: usize,
        batch: bool,
        mut visit: impl FnMut(ConvStrip<'_>, &mut [i8]),
    ) -> bool {
        self.strip_source()
            .strips(output, lanes, batch, false, |s, dst, _| visit(s, dst))
    }

    fn strip_source(&self) -> StripSource<'_> {
        StripSource {
            spec: self.spec,
            first_row: self.first_row,
            base: self.base,
            input: self.input,
            weights: self.channels.weights,
        }
    }
}

/// A band of 3×3 depthwise outputs with complete sixteen-channel blocks.
/// Input and output pixels have the same number of channels. The padding
/// is at most one on each side, so no visible window is smaller than 2×2.
pub struct Depthwise3x3<'a> {
    pub(super) spec: &'a Conv2d,
    pub(super) first_row: usize,
    pub input: &'a [i8],
    pub weights: &'a [i8],
    pub bias: &'a [i32],
    pub shifts: &'a [i8],
    pub rounding: Rounding,
    pub relu: bool,
}

impl Depthwise3x3<'_> {
    /// Describe the first sixteen channels. Subsequent blocks reuse these
    /// runs, offset by 16 input bytes, 16 output bytes and 9×16 weight bytes
    /// per block in the enclosing tensors. One run covers all full windows.
    /// Each clipped row or column and each corner adds at most one run.
    pub fn visit_first_block(
        &self,
        output: &mut [i8],
        visit: impl FnMut(ConvStrip<'_>, &mut [i8], StripRows),
    ) -> bool {
        StripSource {
            spec: *self.spec,
            first_row: self.first_row,
            base: 0,
            input: self.input,
            weights: &self.weights[..9 * 16],
        }
        .strips(output, 16, true, true, visit)
    }
}

/// A checked depthwise INT16 band. The model stores one little-endian
/// weight per tap and one signed 64-bit bias per channel.
pub struct Depthwise16<'a> {
    pub(super) bytes: Conv2d,
    pub(super) first_row: usize,
    pub input: &'a [i8],
    pub weights: &'a [u8],
    pub biases: &'a [u8],
    pub shifts: &'a [u8],
    pub rounding: Rounding,
    pub relu: bool,
}

impl Depthwise16<'_> {
    /// The channel stride in the model's untransposed weights, in halfwords.
    pub fn taps(&self) -> usize {
        self.bytes.kernel[0] * self.bytes.kernel[1]
    }

    /// Visit eight channels with the caller's transposed tap-major weights.
    /// All offsets and strides in the callback are in bytes.
    pub fn visit_strips(
        &self,
        first_channel: usize,
        weights: &[i8; 144],
        out: &mut [i8],
        mut visit: impl FnMut(ConvStrip<'_>, &mut [i8]),
    ) -> bool {
        if first_channel >= self.bytes.input().channels / 2 || !first_channel.is_multiple_of(8) {
            return false;
        }
        StripSource {
            spec: self.bytes,
            first_row: self.first_row,
            base: first_channel * 2,
            input: self.input,
            weights: &weights[..16 * self.taps()],
        }
        .strips(out, 16, true, false, |s, dst, _| visit(s, dst))
    }
}

// Byte geometry shared by INT8 and INT16. In the depthwise case input,
// output and tap offsets all address the same contiguous lane group.
struct StripSource<'a> {
    spec: Conv2d,
    first_row: usize,
    base: usize,
    input: &'a [i8],
    weights: &'a [i8],
}

impl StripSource<'_> {
    fn strips(
        &self,
        output: &mut [i8],
        lanes: usize,
        batch: bool,
        combine: bool,
        mut visit: impl FnMut(ConvStrip<'_>, &mut [i8], StripRows),
    ) -> bool {
        let shape = self.spec.output();
        let row_bytes = shape.width * shape.channels;
        let rows = output.len() / row_bytes;
        if !output.len().is_multiple_of(row_bytes)
            || rows > shape.height.saturating_sub(self.first_row)
        {
            return false;
        }
        let i = self.spec.input();
        let o = self.spec.output();
        let [kh, kw] = self.spec.kernel;
        let [sy, sx] = self.spec.stride;
        let [py, px] = self.spec.padding;
        let depthwise = self.spec.groups != 1;
        let weight_tap = if depthwise { lanes } else { lanes * i.channels };
        let written = lanes.min(o.channels - self.base);
        let input_offset = if depthwise { self.base } else { 0 };
        let read_channels = if depthwise { lanes } else { i.channels };
        if [kh, kw] == [1, 1] && [sy, sx] == [1, 1] && [py, px] == [0, 0] && rows != 0 {
            let pixels = rows * o.width;
            let start = self.first_row * i.width * i.channels + input_offset;
            visit(
                ConvStrip {
                    input: &self.input[start..][..(pixels - 1) * i.channels + read_channels],
                    weights: self.weights,
                    pixels,
                    rows: 1,
                    columns: 1,
                    input_channels: i.channels,
                    input_row_stride: i.width * i.channels,
                    weight_row_stride: weight_tap,
                    input_pixel_stride: i.channels,
                    output_pixel_stride: o.channels,
                },
                &mut output[self.base..][..(pixels - 1) * o.channels + written],
                StripRows::ONE,
            );
            return true;
        }
        let interior_end = ((i.width + px - kw) / sx + 1).min(o.width);
        let interior_start = px.div_ceil(sx);
        let vertical = if batch {
            self.first_row.max(py.div_ceil(sy))
                ..(self.first_row + rows).min((i.height + py - kh) / sy + 1)
        } else {
            0..0
        };
        let mut local_y = 0;
        while local_y < rows {
            let y = self.first_row + local_y;
            // All full-height windows have the same clipping and extents.
            // Compute them once, then advance both slice starts per row.
            let full = vertical.contains(&y);
            let band = if full { vertical.len() } else { 1 };
            let top = y * sy;
            let ky = py.saturating_sub(top);
            let rows = (i.height + py - top).min(kh) - ky;
            let mut x = 0;
            while x < o.width {
                let left = x * sx;
                let kx = px.saturating_sub(left);
                let columns = (i.width + px - left).min(kw) - kx;
                let column = columns < kw && full;
                let pixels = if column {
                    band
                } else if (interior_start..interior_end).contains(&x) {
                    interior_end - x
                } else {
                    1
                };
                let input_start =
                    ((top + ky - py) * i.width + left + kx - px) * i.channels + input_offset;
                let weight_start = (ky * kw + kx) * weight_tap;
                let output_start = (local_y * o.width + x) * o.channels + self.base;
                // Avoid multiplying an unconstrained stride for a singleton run.
                let pixel_stride = if pixels == 1 {
                    0
                } else if column {
                    sy * i.width * i.channels
                } else {
                    sx * i.channels
                };
                let output_stride = if column { row_bytes } else { o.channels };
                let input_len = (rows - 1) * i.width * i.channels
                    + (columns - 1) * i.channels
                    + (pixels - 1) * pixel_stride
                    + read_channels;
                let weight_len = ((rows - 1) * kw + columns) * weight_tap;
                let out_len = (pixels - 1) * output_stride + written;
                let weights = &self.weights[weight_start..][..weight_len];
                let strips = if column { 1 } else { band };
                let (runs, grid) = if combine && strips > 1 {
                    (
                        1,
                        StripRows {
                            count: strips,
                            input_stride: sy * i.width * i.channels,
                            output_stride: row_bytes,
                        },
                    )
                } else {
                    (strips, StripRows::ONE)
                };
                let input_len = input_len + (grid.count - 1) * grid.input_stride;
                let out_len = out_len + (grid.count - 1) * grid.output_stride;
                for dy in 0..runs {
                    let src = input_start + dy * sy * i.width * i.channels;
                    let dst = output_start + dy * row_bytes;
                    visit(
                        ConvStrip {
                            input: &self.input[src..][..input_len],
                            weights,
                            pixels,
                            rows,
                            columns,
                            input_channels: i.channels,
                            input_row_stride: i.width * i.channels,
                            weight_row_stride: kw * weight_tap,
                            input_pixel_stride: pixel_stride,
                            output_pixel_stride: output_stride,
                        },
                        &mut output[dst..][..out_len],
                        grid,
                    );
                }
                x += if column { 1 } else { pixels };
            }
            local_y += band;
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
    for (value, &b) in values.iter_mut().zip(bias) {
        *value = b.checked_add(half)?;
        if !(-524287..=524287).contains(value) {
            return None;
        }
    }
    // Each aligned half contains eight consecutive 20-bit lanes (five
    // words) followed by three unused words. All shifts are fixed.
    for (half, words) in values
        .as_chunks::<8>()
        .0
        .iter()
        .zip(packed.chunks_exact_mut(8))
    {
        let [a, b, c, d, e, f, g, h] = half.map(|v| v as u32 & 0xfffff);
        words[0] = a | (b << 20);
        words[1] = (b >> 12) | (c << 8) | (d << 28);
        words[2] = (d >> 4) | (e << 16);
        words[3] = (e >> 16) | (f << 4) | (g << 24);
        words[4] = (g >> 8) | (h << 12);
    }
    Some((values, packed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Image;

    #[test]
    fn first_depthwise_block_covers_every_pixel_in_at_most_nine_runs() {
        const C: usize = 48;

        fn check(spec: &Conv2d, first_row: usize, end: usize) {
            let image = spec.input();
            let (height, width) = (image.height, image.width);
            let o = spec.output();
            let [sy, sx] = spec.stride;
            let [py, px] = spec.padding;
            let input = [0; 8 * 9 * C];
            let weights = [0; 9 * C];
            let mut output = [0; 8 * 9 * C];
            let layer = Depthwise3x3 {
                spec,
                first_row,
                input: &input[..image.elements().unwrap()],
                weights: &weights,
                bias: &[0; C],
                shifts: &[0; C],
                rounding: Rounding::HalfEven,
                relu: false,
            };
            let len = (end - first_row) * o.width;
            let mut visited = [false; 8 * 9];
            let (mut runs, mut full) = (0, 0);
            let start = output.as_ptr().addr();
            assert!(
                layer.visit_first_block(&mut output[..len * C], |s, dst, grid| {
                    runs += 1;
                    if (s.rows, s.columns) == (3, 3) {
                        full += 1;
                    } else {
                        assert_eq!(grid.count, 1);
                    }
                    for row in 0..grid.count {
                        for p in 0..s.pixels {
                            let d = dst.as_ptr().addr() - start
                                + row * grid.output_stride
                                + p * s.output_pixel_stride;
                            let pixel = d / C;
                            assert_eq!(d % C, 0);
                            assert!(!core::mem::replace(&mut visited[..len][pixel], true));
                            let top = (first_row + pixel / o.width) * sy;
                            let left = (pixel % o.width) * sx;
                            let ky = py.saturating_sub(top);
                            let kx = px.saturating_sub(left);
                            let x = s.input.as_ptr().addr() - input.as_ptr().addr()
                                + row * grid.input_stride
                                + p * s.input_pixel_stride;
                            assert_eq!(x, ((top + ky - py) * width + left + kx - px) * C);
                            assert_eq!(
                                s.weights.as_ptr().addr() - weights.as_ptr().addr(),
                                (ky * 3 + kx) * 16
                            );
                            assert_eq!(s.rows, 3.min(height + py - top) - ky);
                            assert_eq!(s.columns, 3.min(width + px - left) - kx);
                            assert!(s.rows >= 2 && s.columns >= 2);
                        }
                    }
                })
            );
            assert!(runs <= 9 && full <= 1);
            assert!(visited[..len].iter().all(|&v| v));
        }

        for (height, width) in [(3, 3), (3, 7), (6, 3), (5, 5), (7, 8), (8, 9)] {
            let image = Image {
                height,
                width,
                channels: C,
            };
            for [sy, sx] in [[1, 1], [1, 2], [2, 1], [2, 2], [3, 4], [11, 11]] {
                for [py, px] in [[0, 0], [0, 1], [1, 0], [1, 1]] {
                    let spec = Conv2d::new(image, C, [3; 2], [sy, sx], [py, px], C).unwrap();
                    let o = spec.output();
                    for first_row in 0..o.height {
                        for end in first_row + 1..=o.height {
                            check(&spec, first_row, end);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn narrow_depthwise_bands_keep_the_filter_origin_at_padded_edges() {
        for (kh, kw) in [(1, 1), (1, 5), (7, 1), (2, 4), (3, 3)] {
            let image = Image {
                height: 7,
                width: 9,
                channels: 32,
            };
            let (py, px) = (kh / 2, kw / 2);
            let spec = Conv2d::new(image, 32, [kh, kw], [1, 1], [py, px], 32).unwrap();
            let input = [0; 7 * 9 * 32];
            let taps = core::array::from_fn(|i| (i / 16 + 1) as i8);
            let band = Depthwise16 {
                bytes: spec,
                first_row: 0,
                input: &input,
                weights: &[0; 288][..kh * kw * 32],
                biases: &[0; 128],
                shifts: &[0; 16],
                rounding: Rounding::HalfEven,
                relu: false,
            };
            assert_eq!(band.taps(), kh * kw);
            let shape = spec.output();
            let mut output = [0; 8 * 10 * 32];
            let out = &mut output[..shape.elements().unwrap()];
            assert!(band.visit_strips(8, &taps, out, |strip, dst| {
                for p in 0..strip.pixels {
                    let pos = p * strip.output_pixel_stride;
                    assert_eq!(dst[pos], 0);
                    for y in 0..strip.rows {
                        for x in 0..strip.columns {
                            dst[pos] += strip.weights[y * strip.weight_row_stride + x * 16];
                        }
                    }
                }
            }));
            for (p, cell) in out.chunks_exact(32).enumerate() {
                let (y, x) = (p / shape.width, p % shape.width);
                let mut expected = 0;
                for t in 0..kh * kw {
                    if (py..py + 7).contains(&(y + t / kw)) && (px..px + 9).contains(&(x + t % kw))
                    {
                        expected += (t + 1) as i8;
                    }
                }
                assert_eq!(cell[16], expected);
                assert_eq!(cell[0], 0);
            }
        }
    }

    #[test]
    fn column_runs_cover_the_same_pixels_and_taps_in_each_worker_band() {
        extern crate std;
        use super::super::Aligned;
        use std::vec::Vec;

        let image = Image {
            channels: 32,
            height: 11,
            width: 9,
        };
        let input = Aligned([0; 11 * 9 * 32]);
        let weights = Aligned([0; 5 * 5 * 32 * 16]);
        for groups in [1, 32] {
            for (kernel, stride, pad) in [
                ([3; 2], [1; 2], [1; 2]),
                ([3; 2], [2; 2], [1; 2]),
                ([3; 2], [3; 2], [0; 2]),
                ([5; 2], [2; 2], [3; 2]),
                ([5; 2], [1; 2], [2; 2]),
                ([1, 5], [1, 2], [0, 2]),
                ([5, 1], [2, 1], [2, 0]),
                ([3, 5], [2, 3], [1, 2]),
            ] {
                let spec = Conv2d::new(image, 32, kernel, stride, pad, groups).unwrap();
                let o = spec.output();
                for (first_row, end) in [
                    (0, 1),
                    (0, o.height / 2),
                    (o.height / 2, o.height),
                    (0, o.height),
                ] {
                    let block = ConvBlock {
                        spec,
                        first_row,
                        base: 16,
                        input: &input.0,
                        energy_cache: &core::cell::OnceCell::new(),
                        range_cache: &RangeCache::new(),
                        energy_limit: None,
                        channels: ChannelBlock {
                            weights: &weights.0[..kernel[0] * kernel[1] * 32 / groups * 16],
                            bias: &[0; 16],
                            shifts: &[0; 16],
                            rounding: Rounding::HalfUp,
                            lut: None,
                        },
                    };
                    let mut output = Aligned([0; 11 * 9 * 32]);
                    let dest = &mut output.0[..(end - first_row) * o.width * 32];
                    let start = dest.as_ptr() as usize;
                    let mut collect = |batch, combine| {
                        let mut visited = Vec::new();
                        let mut calls = 0;
                        let mut visit = |s: ConvStrip<'_>, y: &mut [i8], grid: StripRows| {
                            calls += 1;
                            assert!(grid.count > 0);
                            if grid.count > 1 {
                                assert_eq!([s.rows, s.columns], kernel);
                            }
                            for dy in 0..grid.count {
                                for p in 0..s.pixels {
                                    let x = dy * grid.input_stride + p * s.input_pixel_stride;
                                    let d = dy * grid.output_stride + p * s.output_pixel_stride;
                                    let channels = if groups == 1 { 32 } else { 16 };
                                    assert!(
                                        x + (s.rows - 1) * s.input_row_stride
                                            + (s.columns - 1) * 32
                                            + channels
                                            <= s.input.len()
                                    );
                                    assert!(
                                        (s.rows - 1) * s.weight_row_stride
                                            + s.columns * 32 / groups * 16
                                            <= s.weights.len()
                                    );
                                    assert!(d + 16 <= y.len());
                                    visited.push((
                                        y.as_ptr() as usize + d - start,
                                        s.input.as_ptr() as usize + x,
                                        s.weights.as_ptr(),
                                        s.rows,
                                        s.columns,
                                    ));
                                }
                            }
                        };
                        assert!(if combine {
                            block.visit_strip_rows(dest, &mut visit)
                        } else if batch {
                            block.visit_batched_strips(dest, |s, y| visit(s, y, StripRows::ONE))
                        } else {
                            block.visit_strips(dest, |s, y| visit(s, y, StripRows::ONE))
                        });
                        visited.sort_unstable();
                        (visited, calls)
                    };
                    let (ordered, rows) = collect(false, false);
                    let (batched, calls) = collect(true, false);
                    let (grid, rectangles) = collect(true, true);
                    assert_eq!(grid, ordered);
                    assert!(rectangles <= calls);
                    if first_row == 0 && end == o.height && kernel == [3, 3] {
                        assert!(rectangles < calls);
                    }
                    assert_eq!(batched, ordered);
                    assert_eq!(batched.len(), (end - first_row) * o.width);
                    assert!(batched.iter().enumerate().all(|(i, p)| p.0 == i * 32 + 16));
                    assert!(calls <= rows);
                    if pad[1] != 0 && end - first_row == o.height {
                        assert!(calls < rows);
                    }
                }
            }
        }
    }

    #[test]
    fn direct_strips_match_individual_patches_and_keep_aligned_loads_inside_the_image() {
        let input =
            super::super::Aligned(core::array::from_fn::<_, { 19 * 21 * 16 }, _>(|i| i as i8));
        for (ic, oc, first_channel) in [
            (1, 8, 0),
            (1, 16, 0),
            (1, 24, 0),
            (1, 24, 16),
            (3, 8, 0),
            (3, 16, 0),
            (3, 24, 0),
            (3, 24, 16),
            (3, 32, 0),
            (3, 32, 16),
            (8, 16, 0),
            (16, 8, 0),
        ] {
            for side in (if ic >= 8 { 2 } else { 3 })..=3 {
                for width in side..=21 {
                    for stride in [1, 2, 3] {
                        let image = Image {
                            channels: ic,
                            height: 19,
                            width,
                        };
                        let spec =
                            Conv2d::new(image, oc, [side; 2], [stride; 2], [1; 2], 1).unwrap();
                        let block = GatheredBlock {
                            first_channel,
                            first_row: 0,
                            spec,
                            input: &input.0[..image.elements().unwrap()],
                            padded: (side * side * ic).next_multiple_of(16),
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
                        block.visit_patches(&mut expected.0[..len], |patch, out| {
                            out.fill(sum(patch))
                        });
                        let mut direct = false;
                        block.visit_with_kernel_strips(
                            &mut actual.0[..len],
                            |run, shape, pitch, lanes, cells| {
                                direct = true;
                                assert_eq!((shape, pitch), ([side, side, ic], oc));
                                assert_eq!(lanes, (oc - first_channel).min(16));
                                assert_eq!((cells.len() - 1) % pitch + 1, lanes);
                                for (pixel, out) in cells.chunks_mut(oc).enumerate() {
                                    let mut value = 0i8;
                                    for row in 0..side {
                                        let offset =
                                            run.offset + pixel * run.step + row * run.pitch;
                                        assert!(
                                            (offset & !15) + if ic == 16 { side * 16 } else { 32 }
                                                <= run.input.len()
                                        );
                                        value = value.wrapping_add(sum(
                                            &run.input[offset..offset + side * ic]
                                        ));
                                    }
                                    out[..lanes].fill(value);
                                }
                                true
                            },
                            |patch, out| out.fill(sum(patch)),
                        );
                        // Column zero touches padding. Column one starts at
                        // stride - 1 and needs a full kernel row.
                        assert_eq!(
                            direct,
                            width >= stride + side - 1,
                            "{side}x{side}, {ic}→{oc}, {width}/{stride}"
                        );
                        assert_eq!(expected.0[..len], actual.0[..len]);
                        // Check gathered rows independently of both strip visitors.
                        let o = spec.output();
                        for (n, cell) in actual.0[..len].chunks_exact(oc).enumerate() {
                            let y = n / o.width * stride;
                            let x = n % o.width * stride;
                            let mut value = 0i8;
                            for row in y..y + side {
                                for col in x..x + side {
                                    if (1..=image.height).contains(&row)
                                        && (1..=width).contains(&col)
                                    {
                                        let start = ((row - 1) * width + col - 1) * ic;
                                        value =
                                            value.wrapping_add(sum(&input.0[start..start + ic]));
                                    }
                                }
                            }
                            assert_eq!(cell[first_channel], value);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn odd_pitches_keep_both_loads_in_bounds_and_preserve_partial_outputs() {
        use super::super::Aligned;

        let data = Aligned(core::array::from_fn::<_, { 13 * 23 * 65 + 1 }, _>(|i| {
            (i * 71) as i8
        }));
        for (k, ic, oc, first) in [
            (1, 17, 32, 16),
            (1, 51, 51, 48),
            (1, 65, 192, 176),
            (3, 33, 33, 16),
            (3, 51, 51, 0),
            (3, 51, 51, 48),
            (3, 65, 65, 0),
            (3, 65, 65, 64),
            (7, 3, 16, 0),
        ] {
            for (stride, offset) in [(1, 0), (2, 0), (1, 1)] {
                let image = Image {
                    width: 23,
                    height: 13,
                    channels: ic,
                };
                let spec = Conv2d::new(image, oc, [k; 2], [stride; 2], [k / 2; 2], 1).unwrap();
                let block = GatheredBlock {
                    first_channel: first,
                    first_row: 1,
                    spec,
                    input: &data.0[offset..][..image.elements().unwrap()],
                    padded: (k * k * ic).next_multiple_of(16),
                    channels: ChannelBlock {
                        weights: &[],
                        bias: &[0; 16],
                        shifts: &[0; 16],
                        rounding: Rounding::HalfEven,
                        lut: None,
                    },
                };
                let mut expected = [71i8; 13 * 23 * 192];
                let mut actual = expected;
                let len = (spec.output().height - 1) * spec.output().width * oc;
                let sum = |x: &[i8]| x.iter().fold(0i8, |s, &v| s.wrapping_add(v));
                block.visit_patches(&mut expected[..len], |patch, cell| cell.fill(sum(patch)));
                let mut direct = 0;
                block.visit_with_kernel_strips(
                    &mut actual[..len],
                    |run, shape, pitch, lanes, cells| {
                        assert_eq!(
                            (shape, pitch, lanes),
                            ([k, k, ic], oc, (oc - first).min(16))
                        );
                        assert_eq!((cells.len() - 1) % pitch, lanes - 1);
                        direct += 1;
                        for (pixel, dest) in cells.chunks_mut(pitch).enumerate() {
                            let mut value = 0i8;
                            for row in 0..k {
                                let start = run.offset + pixel * run.step + row * run.pitch;
                                let end = (start & !15) + (k * ic / 16 + 2) * 16;
                                assert!(end <= run.input.len());
                                value = value.wrapping_add(sum(&run.input[start..start + k * ic]));
                            }
                            dest[..lanes].fill(value);
                        }
                        true
                    },
                    |patch, cell| cell.fill(sum(patch)),
                );
                assert_eq!(direct > 0, offset == 0);
                assert_eq!(actual.as_slice(), expected.as_slice());
            }
        }
    }

    #[test]
    fn small_pointwise_bands_cover_only_the_live_aligned_stores() {
        let image = Image {
            channels: 16,
            height: 1,
            width: 3,
        };
        let input = super::super::Aligned([1; 3 * 16]);
        for (oc, first, align) in [(1, 0, 1), (2, 0, 2), (4, 0, 4), (20, 0, 4), (20, 16, 4)] {
            let block = GatheredBlock {
                spec: Conv2d::new(image, oc, [1, 1], [1, 1], [0, 0], 1).unwrap(),
                first_channel: first,
                first_row: 0,
                input: &input.0,
                padded: 16,
                channels: ChannelBlock {
                    weights: &[],
                    bias: &[0; 16],
                    shifts: &[0; 16],
                    rounding: Rounding::HalfEven,
                    lut: None,
                },
            };
            let mut dest = super::super::Aligned([77; 64]);
            assert!(block.pointwise_band(&mut dest.0[..3 * oc]).is_none());
            if align > 1 {
                assert!(
                    block
                        .pointwise_band_small(&mut dest.0[1..][..3 * oc])
                        .is_none()
                );
            }
            let band = block.pointwise_band_small(&mut dest.0[..3 * oc]).unwrap();
            assert_eq!(band.output.len(), 2 * oc + band.lanes);
            for pixel in band.output.chunks_mut(band.output_stride) {
                assert_eq!(pixel.as_ptr() as usize % align, 0);
                pixel[..band.lanes].fill(0);
            }
            for (i, &byte) in dest.0.iter().enumerate() {
                let live = i < 3 * oc && (first..first + 16).contains(&(i % oc));
                assert_eq!(byte, if live { 0 } else { 77 });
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
    #[test]
    fn compact_patches_preserve_the_unpadded_final_taps_and_band_boundary() {
        extern crate std;
        use std::vec::Vec;
        for (k, c) in [(7, 3), (3, 24), (3, 25), (3, 51), (3, 64), (3, 65), (3, 66)] {
            let image = Image {
                height: 13,
                width: 11,
                channels: c,
            };
            let spec = Conv2d::new(image, 32, [k; 2], [2; 2], [k / 2; 2], 1).unwrap();
            let input: Vec<i8> = (0..image.elements().unwrap())
                .map(|i| (i * 17 + 5) as i8)
                .collect();
            let block = ConvBlock {
                spec,
                first_row: 2,
                base: 16,
                input: &input,
                energy_cache: &core::cell::OnceCell::new(),
                range_cache: &RangeCache::new(),
                energy_limit: None,
                channels: ChannelBlock {
                    weights: &[],
                    bias: &[0; 16],
                    shifts: &[0; 16],
                    rounding: Rounding::HalfUp,
                    lut: None,
                },
            };
            let o = spec.output();
            let mut output = std::vec![77; (o.height-2)*o.width*32];
            let mut row = 2 * o.width;
            let fits = block.visit_compact_patches(&mut output, |patch, dst| {
                assert_eq!(patch.len(), k * k * c);
                assert_eq!(patch.as_ptr() as usize % 16, 0);
                assert_eq!(dst.len(), 16);
                for (i, &v) in patch.iter().enumerate() {
                    let x = (row % o.width * 2 + i / c % k).wrapping_sub(k / 2);
                    let y = (row / o.width * 2 + i / c / k).wrapping_sub(k / 2);
                    let expected = if x < 11 && y < 13 {
                        input[(y * 11 + x) * c + i % c]
                    } else {
                        0
                    };
                    assert_eq!(v, expected);
                }
                dst.fill(1);
                row += 1;
            });
            assert_eq!(fits, k * k * c <= PATCH_CAPACITY);
            assert_eq!(
                row,
                if fits {
                    o.width * o.height
                } else {
                    2 * o.width
                }
            );
            for cell in output.chunks_exact(32) {
                assert_eq!(&cell[..16], &[77; 16]);
                assert_eq!(&cell[16..], &[if fits { 1 } else { 77 }; 16]);
            }
        }
    }
}
