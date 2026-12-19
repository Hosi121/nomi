//! Direct grouped convolution and row-tiled composition. Weights use OIHW order.
mod gelu;
#[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
pub(crate) mod p4;
mod patches;
mod planes;
mod relu;
mod sparse;
#[cfg(feature = "video")]
pub(crate) mod video;
pub use gelu::project_gelu384;
pub use patches::pack_3x3;
pub(crate) use planes::Schedule;
pub use planes::{PlaneExecutor, PlaneJob, SerialPlanes};
pub use relu::ReluBand;
pub use sparse::SparseBand;

use crate::{Error, Image, quant::Requant, silu};
use core::ops::Range;

/// Whether each FP32 pointwise product is fused with its accumulation.
pub const POINTWISE_FMA: bool = cfg!(feature = "pointwise-fma");

#[derive(Clone, Copy, Debug)]
pub struct Conv2d {
    input: Image,
    output: Image,
    pub(crate) kernel: [usize; 2],
    pub(crate) stride: [usize; 2],
    pub(crate) padding: [usize; 2],
    pub(crate) groups: usize,
    weight_len: usize,
}

impl Conv2d {
    pub fn new(
        input: Image,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
    ) -> Result<Self, Error> {
        input.elements()?;
        if groups == 0
            || !input.channels.is_multiple_of(groups)
            || !out_channels.is_multiple_of(groups)
        {
            return Err(Error::InvalidShape);
        }
        fn extent(input: usize, k: usize, s: usize, p: usize) -> Result<usize, Error> {
            if k == 0 || s == 0 {
                return Err(Error::InvalidShape);
            }
            let padded = input
                .checked_add(p)
                .and_then(|n| n.checked_add(p))
                .ok_or(Error::SizeOverflow)?;
            Ok(padded.checked_sub(k).ok_or(Error::InvalidShape)? / s + 1)
        }
        let output = Image {
            channels: out_channels,
            height: extent(input.height, kernel[0], stride[0], padding[0])?,
            width: extent(input.width, kernel[1], stride[1], padding[1])?,
        };
        output.elements()?;
        let weight_len = out_channels
            .checked_mul(input.channels / groups)
            .and_then(|n| n.checked_mul(kernel[0]))
            .and_then(|n| n.checked_mul(kernel[1]))
            .ok_or(Error::SizeOverflow)?;
        Ok(Self {
            input,
            output,
            kernel,
            stride,
            padding,
            groups,
            weight_len,
        })
    }

    /// Restrict a valid horizontal convolution to consecutive output positions.
    /// A unit-stride pointwise filter may also span adjacent NHWC image rows.
    pub(crate) fn column_window(mut self, pixels: usize) -> Self {
        self.input.height = 1;
        self.input.width = (pixels - 1) * self.stride[1] + self.kernel[1];
        self.output.height = 1;
        self.output.width = pixels;
        self
    }

    /// A contiguous set of filters from an already validated dense 1x1.
    pub(crate) fn filter_window(mut self, filters: usize) -> Self {
        debug_assert!(self.is_pointwise() && self.groups == 1);
        debug_assert!(filters > 0 && filters <= self.output.channels);
        self.output.channels = filters;
        self.weight_len = self.input.channels * filters;
        self
    }

    fn is_pointwise(self) -> bool {
        self.kernel == [1, 1] && self.stride == [1, 1] && self.padding == [0, 0]
    }

    /// Input rows touched by a nonempty band of output rows, clipped at image edges.
    pub fn input_rows(self, output: Range<usize>) -> Result<Range<usize>, Error> {
        if output.is_empty() || output.end > self.output.height {
            return Err(Error::InvalidShape);
        }
        let clip = |p: usize| p.saturating_sub(self.padding[0]).min(self.input.height);
        Ok(clip(output.start * self.stride[0])
            ..clip((output.end - 1) * self.stride[0] + self.kernel[0]))
    }

    pub fn input(self) -> Image {
        self.input
    }
    pub fn output(self) -> Image {
        self.output
    }
    pub fn weight_elements(self) -> usize {
        self.weight_len
    }
}

pub trait Arithmetic {
    type Value: Copy;
    type Sum: Copy;
    fn channels(&self) -> usize;
    fn initial(&self, channel: usize) -> Self::Sum;
    fn mac(sum: &mut Self::Sum, a: Self::Value, b: Self::Value);
    /// Accumulate a unit-stride, unpadded 1×1 projection.
    fn pointwise_mac(sum: &mut Self::Sum, input: Self::Value, weight: Self::Value) {
        Self::mac(sum, input, weight);
    }
    fn finish(&self, channel: usize, sum: Self::Sum) -> Self::Value;
}

#[derive(Clone, Copy)]
pub struct Fp32<'a> {
    pub bias: &'a [f32],
    pub use_silu: bool,
}

impl Arithmetic for Fp32<'_> {
    type Value = f32;
    type Sum = f32;
    fn channels(&self) -> usize {
        self.bias.len()
    }
    #[inline(always)]
    fn initial(&self, channel: usize) -> f32 {
        self.bias[channel]
    }
    #[inline(always)]
    fn mac(sum: &mut f32, a: f32, b: f32) {
        *sum += a * b;
    }
    #[inline(always)]
    fn pointwise_mac(sum: &mut f32, input: f32, weight: f32) {
        *sum = pointwise_mac(*sum, weight, input);
    }
    #[inline(always)]
    fn finish(&self, _: usize, sum: f32) -> f32 {
        if self.use_silu { silu(sum) } else { sum }
    }
}

pub struct Int8<'a> {
    bias: &'a [i32],
    scales: &'a [Requant],
    lut: Option<&'a [i8; 256]>,
}

impl Arithmetic for Int8<'_> {
    type Value = i8;
    type Sum = i32;
    fn channels(&self) -> usize {
        self.bias.len()
    }
    #[inline(always)]
    fn initial(&self, channel: usize) -> i32 {
        self.bias[channel]
    }
    #[inline(always)]
    fn mac(sum: &mut i32, a: i8, b: i8) {
        *sum += i32::from(a) * i32::from(b);
    }
    #[inline(always)]
    fn finish(&self, channel: usize, sum: i32) -> i8 {
        let v = self.scales[channel].apply(sum);
        self.lut
            .map_or(v, |table| table[(i16::from(v) + 128) as usize])
    }
}

/// A validated layer. Parameters can borrow mapped flash for the duration of inference.
pub struct Layer<'a, A: Arithmetic> {
    shape: Conv2d,
    weights: &'a [A::Value],
    math: A,
}

// Four neighbouring outputs share adjacent input samples and all three weights.
// A pixel receives products in the same left-to-right order as the scalar path.
#[inline]
fn add_row3<const STEP: usize>(input: &[f32], out: &mut [f32], [a, b, c]: [f32; 3]) {
    out[0] += b * input[0];
    out[0] += c * input[1];
    let end = ((input.len() - 2) / STEP + 1).min(out.len());
    let (interior, right) = out.split_at_mut(end);
    let mut start = STEP - 1;
    let (blocks, tail) = interior[1..].as_chunks_mut::<4>();
    for block in blocks {
        let v = &input[start..][..3 * STEP + 3];
        for (j, value) in block.iter_mut().enumerate() {
            let i = j * STEP;
            *value = ((*value + a * v[i]) + b * v[i + 1]) + c * v[i + 2];
        }
        start += 4 * STEP;
    }
    for o in tail {
        *o = ((*o + a * input[start]) + b * input[start + 1]) + c * input[start + 2];
        start += STEP;
    }
    if let Some(o) = right.first_mut() {
        *o += a * input[input.len() - 2];
        *o += b * input[input.len() - 1];
    }
}

// Keep a full 3x3 sum in one output register whenever all vertical taps exist.
fn add_plane3<const STEP: usize>(
    s: Conv2d,
    filter: &[f32],
    input: &[f32],
    input_y: usize,
    out: &mut [f32],
    output_y: usize,
) {
    const PIXELS: usize = 6;
    let width = s.input.width;
    let end_x = ((width - 2) / STEP + 1).min(s.output.width);
    let coeffs = filter.as_chunks::<3>().0;
    for (dy, row) in out.chunks_exact_mut(s.output.width).enumerate() {
        let top = (dy + output_y) * s.stride[0];
        let py = s.padding[0];
        let ky0 = py.saturating_sub(top).min(3);
        let ky1 = (s.input.height + py).saturating_sub(top).min(3);
        if ky0 == 0 && ky1 == 3 {
            let at = (top - py - input_y) * width;
            let r = [
                &input[at..][..width],
                &input[at + width..][..width],
                &input[at + width * 2..][..width],
            ];
            let (bulk, right) = row.split_at_mut(end_x);
            for (ky, &[_, b, c]) in coeffs.iter().enumerate() {
                bulk[0] += b * r[ky][0];
                bulk[0] += c * r[ky][1];
            }
            let mut start = STEP - 1;
            let [wa, wb, wc] = coeffs[0];
            let [wd, we, wf] = coeffs[1];
            let [wg, wh, wi] = coeffs[2];
            let (tiles, tail) = bulk[1..].as_chunks_mut::<PIXELS>();
            for tile in tiles {
                let stop = start + (PIXELS - 1) * STEP + 3;
                let xa = &r[0][start..stop];
                let xb = &r[1][start..stop];
                let xc = &r[2][start..stop];
                for (i, o) in tile.iter_mut().enumerate() {
                    let j = i * STEP;
                    let mut sum = *o;
                    sum += wa * xa[j];
                    sum += wb * xa[j + 1];
                    sum += wc * xa[j + 2];
                    sum += wd * xb[j];
                    sum += we * xb[j + 1];
                    sum += wf * xb[j + 2];
                    sum += wg * xc[j];
                    sum += wh * xc[j + 1];
                    sum += wi * xc[j + 2];
                    *o = sum;
                }
                start += PIXELS * STEP;
            }
            for o in tail {
                for ky in 0..3 {
                    let x = &r[ky][start..][..3];
                    let [a, b, c] = coeffs[ky];
                    *o = ((*o + a * x[0]) + b * x[1]) + c * x[2];
                }
                start += STEP;
            }
            if let Some(o) = right.first_mut() {
                for (ky, &[a, b, _]) in coeffs.iter().enumerate() {
                    *o += a * r[ky][width - 2];
                    *o += b * r[ky][width - 1];
                }
            }
        } else {
            for (ky, &w) in coeffs.iter().enumerate().take(ky1).skip(ky0) {
                let at = (top + ky - py - input_y) * width;
                add_row3::<STEP>(&input[at..][..width], row, w);
            }
        }
    }
}

#[inline(always)]
pub(crate) fn pointwise_mac(sum: f32, weight: f32, input: f32) -> f32 {
    #[cfg(not(feature = "pointwise-fma"))]
    {
        sum + weight * input
    }

    #[cfg(all(
        feature = "pointwise-fma",
        any(target_arch = "xtensa", target_arch = "riscv32")
    ))]
    {
        nomi_esp_kernels::mul_add(weight, input, sum)
    }

    #[cfg(all(
        feature = "pointwise-fma",
        not(any(target_arch = "xtensa", target_arch = "riscv32"))
    ))]
    {
        libm::fmaf(weight, input, sum)
    }
}

// Keep a short spatial strip in FP registers across the full channel reduction.
// The plane stride and strip length are constants in the ESP inner loop.
#[cfg(any(target_arch = "riscv32", target_arch = "xtensa", test))]
fn add_pointwise_strip<const PLANE: usize, const WIDTH: usize>(
    out: &mut [f32; PLANE],
    weights: &[f32],
    source: &[f32],
) {
    const {
        assert!(PLANE.is_multiple_of(WIDTH));
    }
    let (planes, _) = source.as_chunks::<PLANE>();
    for (y, row) in out.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let mut sum = *row;
        for (&weight, plane) in weights.iter().zip(planes) {
            let input = &plane.as_chunks::<WIDTH>().0[y];
            for x in 0..WIDTH {
                sum[x] = pointwise_mac(sum[x], weight, input[x]);
            }
        }
        *row = sum;
    }
}

// Project adjacent pixels together with an arbitrary input-plane stride.
// A short final strip reads the same channels in the same order.
fn add_pointwise_strided<const WIDTH: usize>(
    out: &mut [f32],
    weights: &[f32],
    source: &[f32],
    plane: usize,
) {
    let length = out.len();
    let (tiles, tail) = out.as_chunks_mut::<WIDTH>();
    for (i, tile) in tiles.iter_mut().enumerate() {
        let mut sum = *tile;
        let strips = source[i * WIDTH..].windows(WIDTH).step_by(plane);
        for (&w, x) in weights.iter().zip(strips) {
            for k in 0..WIDTH {
                sum[k] = pointwise_mac(sum[k], w, x[k]);
            }
        }
        *tile = sum;
    }
    if !tail.is_empty() {
        let first = length - tail.len();
        let strips = source[first..].windows(tail.len()).step_by(plane);
        for (&w, x) in weights.iter().zip(strips) {
            for (o, &v) in tail.iter_mut().zip(x) {
                *o = pointwise_mac(*o, w, v);
            }
        }
    }
}

// The caller supplies one contiguous input plane per weight, in channel order.
pub(crate) fn add_pointwise(out: &mut [f32], weights: &[f32], source: &[f32]) {
    add_pointwise_range(out, weights, source, out.len());
}

/// Number of output rows sharing each input in the selected FP32 kernel.
/// A streamed weight reader can batch one such group per available worker.
pub const fn pointwise_row_group(channels: usize, positions: usize) -> usize {
    // A 24-query attention wave gives each worker two complete P4 strips.
    // Long reductions amortize the four-row setup even on this short tile.
    if cfg!(all(feature = "esp32p4-fp", target_arch = "riscv32"))
        && channels >= 32
        && (positions >= 24 || (positions == 12 && channels >= 64))
    {
        4
    } else {
        1
    }
}

/// Add a block of input channels to existing CHW output planes. Weights are
/// packed as [output, input]. Seed each plane with its bias before the first
/// block and submit blocks in channel order to reproduce a full projection.
pub fn accumulate_pointwise(
    input: &[f32],
    weights: &[f32],
    output: &mut [f32],
    positions: usize,
    executor: &dyn PlaneExecutor,
) -> Result<(), Error> {
    if positions == 0 || input.is_empty() || output.is_empty() {
        return Err(Error::InvalidShape);
    }
    let channels = input.len() / positions;
    if !input.len().is_multiple_of(positions)
        || !output.len().is_multiple_of(positions)
        || channels.checked_mul(output.len() / positions) != Some(weights.len())
    {
        return Err(Error::Length);
    }
    #[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
    if (p4::Projection {
        weights,
        row_stride: channels,
        bias: None,
        use_silu: false,
    })
    .run(
        &[input],
        output,
        positions,
        &mut Schedule {
            executor,
            checkpoint: &mut || {},
        },
    ) {
        return Ok(());
    }
    executor.for_each(output, positions, input.len(), &mut || {}, &|row, dst| {
        add_pointwise(dst, &weights[row * channels..][..channels], input);
    });
    Ok(())
}

fn add_pointwise_range(out: &mut [f32], weights: &[f32], source: &[f32], stride: usize) {
    #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
    if stride.is_multiple_of(4) && out.len() >= 8 {
        let begin = out.as_ptr().align_offset(16);
        let end = begin + (out.len() - begin) / 8 * 8;
        if end > begin
            && nomi_esp_kernels::project::<{ POINTWISE_FMA }>(
                &mut out[begin..end],
                weights,
                &source[begin..],
                stride,
            )
        {
            if begin > 0 {
                add_pointwise_strided::<14>(&mut out[..begin], weights, source, stride);
            }
            if end < out.len() {
                add_pointwise_strided::<14>(&mut out[end..], weights, &source[end..], stride);
            }
            return;
        }
    }
    if out.len() != stride {
        return add_pointwise_strided::<14>(out, weights, source, stride);
    }
    #[cfg(any(target_arch = "riscv32", target_arch = "xtensa", test))]
    if let Ok(plane) = (&mut *out).try_into() {
        return add_pointwise_strip::<49, 7>(plane, weights, source);
    }
    #[cfg(any(target_arch = "riscv32", target_arch = "xtensa", test))]
    if let Ok(plane) = (&mut *out).try_into() {
        return add_pointwise_strip::<392, 14>(plane, weights, source);
    }
    #[cfg(any(target_arch = "riscv32", target_arch = "xtensa", test))]
    if let Ok(plane) = (&mut *out).try_into() {
        return add_pointwise_strip::<3136, 14>(plane, weights, source);
    }
    #[cfg(any(target_arch = "riscv32", target_arch = "xtensa", test))]
    {
        const WIDTH: usize = 14;
        if out.len() >= WIDTH && weights.len() >= 8 {
            return add_pointwise_strided::<WIDTH>(out, weights, source, out.len());
        }
    }
    let n = out.len();
    // Keep each output in a register across four input channels.
    let (blocks, tail) = weights.as_chunks::<4>();
    let mut planes = source.chunks_exact(n);
    for &[a, b, c, d] in blocks {
        let (x, y, z, t) = (
            planes.next().unwrap(),
            planes.next().unwrap(),
            planes.next().unwrap(),
            planes.next().unwrap(),
        );
        for i in 0..n {
            let sum = pointwise_mac(out[i], a, x[i]);
            let sum = pointwise_mac(sum, b, y[i]);
            let sum = pointwise_mac(sum, c, z[i]);
            out[i] = pointwise_mac(sum, d, t[i]);
        }
    }
    for (&w, plane) in tail.iter().zip(planes) {
        for (o, &v) in out.iter_mut().zip(plane) {
            *o = pointwise_mac(*o, w, v);
        }
    }
}

// Accumulate all input channels of one group into a single output plane.
fn add_spatial(
    s: Conv2d,
    filters: &[f32],
    input: &[f32],
    input_rows: Range<usize>,
    out: &mut [f32],
    output_y: usize,
) {
    #[cfg(any(
        all(feature = "esp32s3-fp", target_arch = "xtensa"),
        all(feature = "esp32p4-fp", target_arch = "riscv32")
    ))]
    if s.kernel == [3, 3]
        && s.padding == [1, 1]
        && s.stride[0] == s.stride[1]
        && (nomi_esp_kernels::Spatial3 {
            input,
            weights: filters,
            width: s.input.width,
            height: input_rows.len(),
            step: s.stride[0],
        })
        .add(out, output_y == 0)
    {
        return;
    }
    let area = input_rows.len() * s.input.width;
    let taps = s.kernel[0] * s.kernel[1];
    for (filter, plane) in filters.chunks_exact(taps).zip(input.chunks_exact(area)) {
        accumulate_spatial_plane(s, filter, plane, input_rows.start, out, output_y);
    }
}

// Add one input channel into one output channel, in kernel row/column order.
fn accumulate_spatial_plane(
    s: Conv2d,
    filter: &[f32],
    plane: &[f32],
    input_y: usize,
    out: &mut [f32],
    output_y: usize,
) {
    let kw = s.kernel[1];
    let [sy, sx] = s.stride;
    let [py, px] = s.padding;
    if s.kernel == [3, 3] && px == 1 && s.input.width >= 3 {
        match sx {
            1 => return add_plane3::<1>(s, filter, plane, input_y, out, output_y),
            2 => return add_plane3::<2>(s, filter, plane, input_y, out, output_y),
            _ => {}
        }
    }
    for (ky, weights) in filter.chunks_exact(kw).enumerate() {
        let y0 = py.saturating_sub(ky).div_ceil(sy).max(output_y);
        let y1 = (s.input.height + py)
            .saturating_sub(ky)
            .div_ceil(sy)
            .min(output_y + out.len() / s.output.width);
        if kw == 3 && px == 1 && s.input.width >= 3 && (sx == 1 || sx == 2) {
            let coefficients = [weights[0], weights[1], weights[2]];
            for y in y0..y1 {
                let left = (y * sy + ky - py - input_y) * s.input.width;
                let dst = (y - output_y) * s.output.width;
                let input = &plane[left..][..s.input.width];
                let row = &mut out[dst..][..s.output.width];
                if sx == 1 {
                    add_row3::<1>(input, row, coefficients);
                } else {
                    add_row3::<2>(input, row, coefficients);
                }
            }
            continue;
        }
        for (kx, &w) in weights.iter().enumerate() {
            let x0 = px.saturating_sub(kx).div_ceil(sx).min(s.output.width);
            let x1 = (s.input.width + px)
                .saturating_sub(kx)
                .div_ceil(sx)
                .min(s.output.width);
            if x0 >= x1 {
                continue;
            }
            for y in y0..y1 {
                let left = (y * sy + ky - py - input_y) * s.input.width + (x0 * sx + kx - px);
                let dst = (y - output_y) * s.output.width;
                let row = &mut out[dst + x0..dst + x1];
                let values = &plane[left..left + (x1 - x0 - 1) * sx + 1];
                match sx {
                    1 => {
                        for (o, &v) in row.iter_mut().zip(values) {
                            *o += w * v;
                        }
                    }
                    2 => {
                        for (o, &v) in row.iter_mut().zip(values.iter().step_by(2)) {
                            *o += w * v;
                        }
                    }
                    _ => {
                        for (o, &v) in row.iter_mut().zip(values.iter().step_by(sx)) {
                            *o += w * v;
                        }
                    }
                }
            }
        }
    }
}
impl<'a> Layer<'a, Fp32<'a>> {
    /// Traverse adjacent output columns together, preserving the accumulation order
    /// within each pixel. All temporary values live in the output tensor.
    pub fn run(&self, input: &[f32], output: &mut [f32]) -> Result<(), Error> {
        self.run_scheduled(input, output, &SerialPlanes)
    }

    /// Schedule disjoint output channels (or pixel ranges for one projection).
    /// All work joins before the borrowed input, weights or output are released.
    pub fn run_scheduled(
        &self,
        input: &[f32],
        output: &mut [f32],
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        self.run_with(
            input,
            output,
            &mut Schedule {
                executor,
                checkpoint: &mut || {},
            },
        )
    }

    /// Project two CHW channel groups in concatenation order without copying
    /// either activation. Bias and the output activation are applied once.
    pub fn project_joined(
        &self,
        left: &[f32],
        right: &[f32],
        output: &mut [f32],
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        let s = self.shape;
        if !s.is_pointwise() || s.groups != 1 {
            return Err(Error::InvalidShape);
        }
        let plane = s.input.height * s.input.width;
        if left.is_empty()
            || right.is_empty()
            || !left.len().is_multiple_of(plane)
            || left.len().checked_add(right.len()) != Some(s.input.elements()?)
            || output.len() != s.output.elements()?
        {
            return Err(Error::Length);
        }
        #[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
        if (p4::Projection {
            weights: self.weights,
            row_stride: s.input.channels,
            bias: Some(self.math.bias),
            use_silu: self.math.use_silu,
        })
        .run(
            &[left, right],
            output,
            plane,
            &mut Schedule {
                executor,
                checkpoint: &mut || {},
            },
        ) {
            return Ok(());
        }
        let split = left.len() / plane;
        let project = |channel: usize, offset: usize, out: &mut [f32]| {
            let row = &self.weights[channel * s.input.channels..][..s.input.channels];
            out.fill(self.math.bias[channel]);
            add_pointwise_range(out, &row[..split], &left[offset..], plane);
            add_pointwise_range(out, &row[split..], &right[offset..], plane);
            if self.math.use_silu {
                for value in out {
                    *value = silu(*value);
                }
            }
        };
        let cost = plane.saturating_mul(s.input.channels);
        if s.output.channels == 1 {
            executor.for_ranges(output, cost, &mut || {}, &|at, out| project(0, at, out));
        } else {
            executor.for_each(output, plane, cost, &mut || {}, &|c, out| {
                project(c, 0, out)
            });
        }
        Ok(())
    }

    pub(crate) fn run_with(
        &self,
        input: &[f32],
        output: &mut [f32],
        schedule: &mut Schedule,
    ) -> Result<(), Error> {
        self.run_window(
            input,
            0..self.shape.input.height,
            output,
            0..self.shape.output.height,
            schedule,
        )
    }

    /// Execute an output band using just its input rows. Both buffers are packed
    /// CHW bands. Each channel of `input` covers exactly `shape().input_rows(rows)`.
    pub fn run_band_scheduled(
        &self,
        input: &[f32],
        rows: Range<usize>,
        output: &mut [f32],
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        self.run_window(
            input,
            self.shape.input_rows(rows.clone())?,
            output,
            rows,
            &mut Schedule {
                executor,
                checkpoint: &mut || {},
            },
        )
    }

    fn run_window(
        &self,
        input: &[f32],
        input_rows: Range<usize>,
        output: &mut [f32],
        rows: Range<usize>,
        schedule: &mut Schedule,
    ) -> Result<(), Error> {
        let s = self.shape;
        let ip = input_rows.len() * s.input.width;
        let op = rows.len() * s.output.width;
        if input.len() != ip * s.input.channels || output.len() != op * s.output.channels {
            return Err(Error::Length);
        }
        if ip == 0 {
            for (dest, &bias) in output.chunks_exact_mut(op).zip(self.math.bias) {
                dest.fill(if self.math.use_silu { silu(bias) } else { bias });
            }
            return Ok(());
        }
        let ic = s.input.channels / s.groups;
        let oc = s.output.channels / s.groups;
        let [kh, kw] = s.kernel;
        let cost = op.saturating_mul(ic * kh * kw);
        let pointwise = s.is_pointwise();
        #[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
        if pointwise
            && s.groups == 1
            && (p4::Projection {
                weights: self.weights,
                row_stride: ic,
                bias: Some(self.math.bias),
                use_silu: self.math.use_silu,
            })
            .run(&[input], output, op, schedule)
        {
            return Ok(());
        }
        // A pair uses a single stream of input loads for two independent
        // accumulators. Keep whole groups together and both workers busy.
        #[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
        if s.kernel == [3; 2]
            && s.padding == [1; 2]
            && s.stride[0] == s.stride[1]
            && matches!(s.stride[0], 1 | 2)
            && s.output.width >= 8
            && input_rows.len() >= 2
            && oc.is_multiple_of(2)
            && (s.output.channels.is_multiple_of(4)
                || schedule.executor.parallelism(s.output.channels, cost) == 1)
        {
            schedule.executor.for_each(
                output,
                2 * op,
                cost.saturating_mul(2),
                schedule.checkpoint,
                &|pair, out| {
                    let first = 2 * pair;
                    let filters = &self.weights[first * ic * 9..][..2 * ic * 9];
                    let group = &input[(first / oc) * ic * ip..][..ic * ip];
                    out[..op].fill(self.math.bias[first]);
                    out[op..].fill(self.math.bias[first + 1]);
                    let kernel = nomi_esp_kernels::Spatial3 {
                        input: group,
                        weights: filters,
                        width: s.input.width,
                        height: input_rows.len(),
                        step: s.stride[0],
                    };
                    // run_window checked lengths and derived these input
                    // bounds from the padded convolution geometry.
                    if !kernel.add_pair(out, rows.start == 0) {
                        for (dst, w) in out.chunks_exact_mut(op).zip(filters.chunks_exact(ic * 9)) {
                            add_spatial(s, w, group, input_rows.clone(), dst, rows.start);
                        }
                    }
                    if self.math.use_silu {
                        for v in out {
                            *v = silu(*v);
                        }
                    }
                },
            );
            return Ok(());
        }
        // A channel-tiled plan can project just one channel across a large
        // image. Each core can reduce distinct pixels using the full input stride.
        if pointwise && s.output.channels == 1 {
            schedule
                .executor
                .for_ranges(output, cost, schedule.checkpoint, &|offset, out| {
                    out.fill(self.math.bias[0]);
                    add_pointwise_range(out, self.weights, &input[offset..], ip);
                    if self.math.use_silu {
                        for v in out {
                            *v = silu(*v);
                        }
                    }
                });
            return Ok(());
        }
        schedule
            .executor
            .for_each(output, op, cost, schedule.checkpoint, &|channel, out| {
                out.fill(self.math.bias[channel]);
                let filters = &self.weights[channel * ic * kh * kw..][..ic * kh * kw];
                let group = &input[(channel / oc) * ic * ip..][..ic * ip];
                if pointwise {
                    add_pointwise(out, filters, group);
                } else {
                    add_spatial(s, filters, group, input_rows.clone(), out, rows.start);
                }
                if self.math.use_silu {
                    for v in out {
                        *v = silu(*v);
                    }
                }
            });
        Ok(())
    }

    pub(crate) fn run_in_place(
        &self,
        data: &mut [f32],
        scratch: &mut [f32],
        schedule: &mut Schedule,
    ) -> Result<(), Error> {
        let s = self.shape;
        if s.input != s.output || s.stride != [1, 1] || s.input.elements()? != data.len() {
            return Err(Error::InvalidShape);
        }
        let channels = s.input.channels;
        let plane = s.input.height * s.input.width;
        match (s.kernel, s.padding, s.groups) {
            ([1, 1], [0, 0], 1) => {
                let tile = (scratch.len() / channels).min(plane);
                if tile == 0 {
                    return Err(Error::ScratchTooSmall { required: channels });
                }
                for first in (0..plane).step_by(tile) {
                    let n = tile.min(plane - first);
                    let inputs = &mut scratch[..channels * n];
                    for (src, dst) in data.chunks_exact(plane).zip(inputs.chunks_exact_mut(n)) {
                        dst.copy_from_slice(&src[first..first + n]);
                    }
                    schedule.executor.for_each(
                        data,
                        plane,
                        channels * n,
                        schedule.checkpoint,
                        &|c, row| {
                            let dest = &mut row[first..first + n];
                            dest.fill(self.math.bias[c]);
                            add_pointwise(dest, &self.weights[c * channels..][..channels], inputs);
                            if self.math.use_silu {
                                for v in dest {
                                    *v = silu(*v);
                                }
                            }
                        },
                    );
                }
            }
            ([3, 3], [1, 1], groups) if groups == channels => {
                let input = scratch
                    .get_mut(..plane)
                    .ok_or(Error::ScratchTooSmall { required: plane })?;
                for (c, dest) in data.chunks_exact_mut(plane).enumerate() {
                    (schedule.checkpoint)();
                    input.copy_from_slice(dest);
                    dest.fill(self.math.bias[c]);
                    accumulate_spatial_plane(s, &self.weights[c * 9..][..9], input, 0, dest, 0);
                    if self.math.use_silu {
                        for v in dest {
                            *v = silu(*v);
                        }
                    }
                }
            }
            _ => return Err(Error::InvalidShape),
        }
        Ok(())
    }

    fn add_plane(
        &self,
        output_channel: usize,
        input_within_group: usize,
        values: &[f32],
        input_y: usize,
        out: &mut [f32],
        output_y: usize,
    ) {
        let s = self.shape;
        let taps = s.kernel[0] * s.kernel[1];
        let start = (output_channel * (s.input.channels / s.groups) + input_within_group) * taps;
        let filter = &self.weights[start..start + taps];
        if s.is_pointwise() {
            let start = (output_y - input_y) * s.input.width;
            for (o, &v) in out.iter_mut().zip(&values[start..]) {
                *o = pointwise_mac(*o, filter[0], v);
            }
        } else {
            accumulate_spatial_plane(s, filter, values, input_y, out, output_y);
        }
    }

    pub fn fp32(
        shape: Conv2d,
        weights: &'a [f32],
        bias: &'a [f32],
        use_silu: bool,
    ) -> Result<Self, Error> {
        Self::build(shape, weights, Fp32 { bias, use_silu })
    }
}

impl<'a> Layer<'a, Int8<'a>> {
    pub fn run(&self, input: &[i8], output: &mut [i8]) -> Result<(), Error> {
        self.run_reference(input, output)
    }

    /// Bias is expressed in accumulator units. Scales are right shifts per output channel.
    pub fn int8(
        shape: Conv2d,
        weights: &'a [i8],
        bias: &'a [i32],
        scales: &'a [Requant],
        lut: Option<&'a [i8; 256]>,
    ) -> Result<Self, Error> {
        if scales.len() != shape.output.channels {
            return Err(Error::Length);
        }
        let layer = Self::build(shape, weights, Int8 { bias, scales, lut })?;
        let per_channel = shape.weight_len / shape.output.channels;
        // Bound every partial sum for every possible input. Do this once at preparation.
        for (&b, row) in bias.iter().zip(weights.chunks_exact(per_channel)) {
            let bound: i64 = row.iter().map(|&w| i64::from(w).abs() * 128).sum();
            if i64::from(b) - bound < i64::from(i32::MIN)
                || i64::from(b) + bound > i64::from(i32::MAX)
            {
                return Err(Error::InvalidQuantization);
            }
        }
        Ok(layer)
    }
}

impl<'a, A: Arithmetic> Layer<'a, A> {
    fn build(shape: Conv2d, weights: &'a [A::Value], math: A) -> Result<Self, Error> {
        if weights.len() != shape.weight_len || math.channels() != shape.output.channels {
            return Err(Error::Length);
        }
        Ok(Self {
            shape,
            weights,
            math,
        })
    }

    pub fn shape(&self) -> Conv2d {
        self.shape
    }

    pub fn run_reference(&self, input: &[A::Value], output: &mut [A::Value]) -> Result<(), Error> {
        if input.len() != self.shape.input.elements()?
            || output.len() != self.shape.output.elements()?
        {
            return Err(Error::Length);
        }
        self.rows(
            input,
            self.shape.input.height,
            0,
            self.shape.output.height,
            output,
        );
        Ok(())
    }

    // Input is planar with input_height stored rows. The output packs just the requested rows.
    fn rows(
        &self,
        input: &[A::Value],
        input_height: usize,
        y_start: usize,
        count: usize,
        output: &mut [A::Value],
    ) {
        let s = self.shape;
        let in_per_group = s.input.channels / s.groups;
        let out_per_group = s.output.channels / s.groups;
        let [kh, kw] = s.kernel;
        let [sy, sx] = s.stride;
        let [py, px] = s.padding;
        let plane = input_height * s.input.width;
        for (oc, out_plane) in output.chunks_exact_mut(count * s.output.width).enumerate() {
            let channel_start = oc / out_per_group * in_per_group;
            let weights = &self.weights[oc * in_per_group * kh * kw..][..in_per_group * kh * kw];
            for (j, out_row) in out_plane.chunks_exact_mut(s.output.width).enumerate() {
                let top = (y_start + j) * sy;
                let ky0 = py.saturating_sub(top).min(kh);
                let ky1 = (input_height + py).saturating_sub(top).min(kh);
                for (x, value) in out_row.iter_mut().enumerate() {
                    let left = x * sx;
                    let kx0 = px.saturating_sub(left).min(kw);
                    let kx1 = (s.input.width + px).saturating_sub(left).min(kw);
                    let mut sum = self.math.initial(oc);
                    for (ic, filter) in weights.chunks_exact(kh * kw).enumerate() {
                        for ky in ky0..ky1 {
                            if kx0 >= kx1 {
                                continue;
                            }
                            let base = (channel_start + ic) * plane
                                + (top + ky - py) * s.input.width
                                + (left + kx0 - px);
                            let pixels = &input[base..base + (kx1 - kx0)];
                            let coeffs = &filter[ky * kw + kx0..ky * kw + kx1];
                            for (&a, &b) in pixels.iter().zip(coeffs) {
                                if cfg!(feature = "pointwise-fma") && s.is_pointwise() {
                                    A::pointwise_mac(&mut sum, a, b);
                                } else {
                                    A::mac(&mut sum, a, b);
                                }
                            }
                        }
                    }
                    *value = self.math.finish(oc, sum);
                }
            }
        }
    }
}

/// Scratch elements required to consume a producer's output in strips.
pub fn tile_elements(image: Image, rows: usize) -> Result<usize, Error> {
    image.elements()?;
    if rows == 0 {
        return Err(Error::InvalidShape);
    }
    Ok(image.channels * image.width * rows.min(image.height))
}

/// Stream a spatial convolution directly into a stride-one, unpadded 1x1 consumer.
/// Scratch stores the intermediate tensor only. The caller supplies full input and output.
pub fn run_pointwise_pair<A: Arithmetic, B: Arithmetic<Value = A::Value>>(
    first: &Layer<'_, A>,
    next: &Layer<'_, B>,
    input: &[A::Value],
    output: &mut [A::Value],
    rows: usize,
    scratch: &mut [A::Value],
) -> Result<(), Error> {
    let middle = first.shape.output;
    let s = next.shape;
    if middle != s.input || s.kernel != [1, 1] || s.stride != [1, 1] || s.padding != [0, 0] {
        return Err(Error::InvalidShape);
    }
    if input.len() != first.shape.input.elements()? || output.len() != s.output.elements()? {
        return Err(Error::Length);
    }
    let required = tile_elements(middle, rows)?;
    if scratch.len() < required {
        return Err(Error::ScratchTooSmall { required });
    }
    let plane = middle.height * middle.width;
    let in_per_group = middle.channels / s.groups;
    let out_per_group = s.output.channels / s.groups;
    for y in (0..middle.height).step_by(rows) {
        let count = rows.min(middle.height - y);
        let strip = count * middle.width;
        let tile = &mut scratch[..strip * middle.channels];
        first.rows(input, first.shape.input.height, y, count, tile);
        for (oc, channel) in output.chunks_exact_mut(plane).enumerate() {
            let offset = oc / out_per_group * in_per_group * strip;
            let weights = &next.weights[oc * in_per_group..][..in_per_group];
            for (pos, value) in channel[y * middle.width..][..strip].iter_mut().enumerate() {
                let mut sum = next.math.initial(oc);
                for (i, &w) in weights.iter().enumerate() {
                    B::pointwise_mac(&mut sum, tile[offset + i * strip + pos], w);
                }
                *value = next.math.finish(oc, sum);
            }
        }
    }
    Ok(())
}

/// Maximum intermediate plane elements needed for a strip of final output rows.
pub fn channel_pair_scratch(
    middle: Image,
    kernel_y: usize,
    stride_y: usize,
    output_rows: usize,
) -> Result<usize, Error> {
    middle.elements()?;
    if kernel_y == 0 || stride_y == 0 || output_rows == 0 {
        return Err(Error::InvalidShape);
    }
    let rows = (output_rows - 1)
        .saturating_mul(stride_y)
        .saturating_add(kernel_y)
        .min(middle.height);
    Ok(rows * middle.width)
}

/// Stream each output channel of the first layer directly into a second convolution.
/// The input channels can occupy separate planar spans, for example after a channel concat.
pub fn run_channel_pair<'a, 'b>(
    first: &Layer<'a, Fp32<'a>>,
    next: &Layer<'b, Fp32<'b>>,
    sources: &[&[f32]],
    output: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), Error> {
    run_channel_pair_rows(
        first,
        next,
        sources,
        output,
        next.shape.output.height,
        scratch,
    )
}

/// For each output strip, compute the intermediate rows it reads, including the halo.
pub fn run_channel_pair_rows<'a, 'b>(
    first: &Layer<'a, Fp32<'a>>,
    next: &Layer<'b, Fp32<'b>>,
    sources: &[&[f32]],
    output: &mut [f32],
    rows: usize,
    scratch: &mut [f32],
) -> Result<(), Error> {
    channel_pair_with(
        first,
        next,
        sources,
        output,
        rows,
        scratch,
        &mut Schedule {
            executor: &SerialPlanes,
            checkpoint: &mut || {},
        },
    )
}

pub(crate) fn channel_pair_with<'a, 'b>(
    first: &Layer<'a, Fp32<'a>>,
    next: &Layer<'b, Fp32<'b>>,
    sources: &[&[f32]],
    output: &mut [f32],
    rows: usize,
    scratch: &mut [f32],
    schedule: &mut Schedule,
) -> Result<(), Error> {
    let plane = first.shape.input.height * first.shape.input.width;
    let mut channels = 0usize;
    for &s in sources {
        if !s.len().is_multiple_of(plane) {
            return Err(Error::Length);
        }
        channels = channels
            .checked_add(s.len() / plane)
            .ok_or(Error::SizeOverflow)?;
    }
    if channels != first.shape.input.channels {
        return Err(Error::Length);
    }
    pair_rows(
        first,
        next,
        PairInput::Resident(sources),
        output,
        rows,
        scratch,
        schedule,
    )
}

pub(crate) type ReadFloats<'a> = dyn FnMut(usize, &mut [f32]) -> Result<(), Error> + 'a;

enum PairInput<'a> {
    Resident(&'a [&'a [f32]]),
    Reader {
        read: &'a mut ReadFloats<'a>,
        buffer: &'a mut [f32],
    },
}

/// The row reader uses flat CHW element offsets, so mapped bytes, a file or a
/// camera frame can supply the same original FP32 values. Halos may be reread.
pub(crate) fn channel_pair_from_reader<'a, 'b>(
    first: &Layer<'a, Fp32<'a>>,
    next: &Layer<'b, Fp32<'b>>,
    read: &mut ReadFloats<'_>,
    output: &mut [f32],
    rows: usize,
    scratch: &mut [f32],
    schedule: &mut Schedule,
) -> Result<(), Error> {
    let (a, b) = (first.shape, next.shape);
    let middle = channel_pair_scratch(
        a.output,
        b.kernel[0],
        b.stride[0],
        rows.min(b.output.height),
    )?;
    let source = channel_pair_scratch(a.input, a.kernel[0], a.stride[0], middle / a.output.width)?
        .checked_mul(a.input.channels)
        .ok_or(Error::SizeOverflow)?;
    let required = middle.checked_add(source).ok_or(Error::SizeOverflow)?;
    let work = scratch
        .get_mut(..required)
        .ok_or(Error::ScratchTooSmall { required })?;
    let (tile, buffer) = work.split_at_mut(middle);
    pair_rows(
        first,
        next,
        PairInput::Reader { read, buffer },
        output,
        rows,
        tile,
        schedule,
    )
}

fn pair_rows<'a, 'b>(
    first: &Layer<'a, Fp32<'a>>,
    next: &Layer<'b, Fp32<'b>>,
    mut input: PairInput<'_>,
    output: &mut [f32],
    rows: usize,
    scratch: &mut [f32],
    schedule: &mut Schedule,
) -> Result<(), Error> {
    let (a, b) = (first.shape, next.shape);
    if a.output != b.input || output.len() != b.output.elements()? {
        return Err(Error::InvalidShape);
    }
    let required = channel_pair_scratch(
        a.output,
        b.kernel[0],
        b.stride[0],
        rows.min(b.output.height),
    )?;
    let op = b.output.width * b.output.height;
    if scratch.len() < required {
        return Err(Error::ScratchTooSmall { required });
    }
    for (o, &bias) in output.chunks_exact_mut(op).zip(next.math.bias) {
        o.fill(bias);
    }
    let (ig1, og1) = (a.input.channels / a.groups, a.output.channels / a.groups);
    let (ig2, og2) = (b.input.channels / b.groups, b.output.channels / b.groups);
    for y in (0..b.output.height).step_by(rows) {
        let end = y + rows.min(b.output.height - y);
        let Range {
            start: top,
            end: bottom,
        } = b.input_rows(y..end)?;
        if top == bottom {
            continue;
        }
        let tile = &mut scratch[..(bottom - top) * a.output.width];
        let loaded;
        let (sources, input_y, ip) = match &mut input {
            PairInput::Resident(sources) => (*sources, 0, a.input.height * a.input.width),
            PairInput::Reader { read, buffer } => {
                let Range { start, end: stop } = a.input_rows(top..bottom)?;
                let plane = (stop - start) * a.input.width;
                let slab = &mut buffer[..plane * a.input.channels];
                if plane != 0 {
                    for (channel, dest) in slab.chunks_exact_mut(plane).enumerate() {
                        read((channel * a.input.height + start) * a.input.width, dest)?;
                    }
                }
                loaded = [&*slab];
                // An entirely padded band contributes bias alone.
                (&loaded[..usize::from(plane != 0)], start, plane)
            }
        };
        for c in 0..a.output.channels {
            (schedule.checkpoint)();
            tile.fill(first.math.bias[c]);
            let base = c / og1 * ig1;
            // Walk source spans in channel order. Restrict every group to its own input interval.
            let mut source_start = 0;
            for &s in sources {
                let source_end = source_start + s.len() / ip;
                for i in base.max(source_start)..(base + ig1).min(source_end) {
                    let index = (i - source_start) * ip;
                    first.add_plane(c, i - base, &s[index..index + ip], input_y, tile, top);
                }
                source_start = source_end;
            }
            if first.math.use_silu {
                for v in &mut *tile {
                    *v = silu(*v);
                }
            }
            let group = c / ig2 * og2;
            let dest = &mut output[group * op..(group + og2) * op];
            let cost = (end - y)
                .saturating_mul(b.output.width)
                .saturating_mul(b.kernel[0] * b.kernel[1]);
            schedule
                .executor
                .for_each(dest, op, cost, &mut || {}, &|j, o| {
                    next.add_plane(
                        j + group,
                        c % ig2,
                        tile,
                        top,
                        &mut o[y * b.output.width..end * b.output.width],
                        y,
                    );
                });
        }
    }
    if next.math.use_silu {
        for o in output {
            *o = silu(*o);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;

    use self::std::vec::Vec;
    use super::add_pointwise;

    #[test]
    fn hidden_blocks_match_a_full_projection_including_bias() {
        use super::{Conv2d, Image, Layer, SerialPlanes, accumulate_pointwise};
        for width in [1, 7, 16, 49] {
            let image = Image {
                channels: 11,
                height: 1,
                width,
            };
            let shape = Conv2d::new(image, 3, [1; 2], [1; 2], [0; 2], 1).unwrap();
            let weights: Vec<_> = (0..33).map(|i| (i as f32 - 12.) / 11.).collect();
            let input: Vec<_> = (0..image.channels * width)
                .map(|i| ((i * 17 % 29) as f32 - 14.) / 9.)
                .collect();
            let bias = [-3.1, 0.6, 9.];
            let mut full = std::vec![0.; 3 * width];
            Layer::fp32(shape, &weights, &bias, false)
                .unwrap()
                .run(&input, &mut full)
                .unwrap();
            for block in [1, 3, 7, 11] {
                let mut out: Vec<_> = bias
                    .iter()
                    .flat_map(|&b| core::iter::repeat_n(b, width))
                    .collect();
                for first in (0..image.channels).step_by(block) {
                    let end = (first + block).min(image.channels);
                    let packed: Vec<_> = weights
                        .chunks_exact(image.channels)
                        .flat_map(|row| row[first..end].iter().copied())
                        .collect();
                    accumulate_pointwise(
                        &input[first * width..end * width],
                        &packed,
                        &mut out,
                        width,
                        &SerialPlanes,
                    )
                    .unwrap();
                }
                assert!(
                    out.iter()
                        .zip(&full)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
        let mut unchanged = [0.3; 4];
        for (positions, weights) in [(0, 4), (3, 4), (2, 3)] {
            assert!(
                accumulate_pointwise(
                    &[1.; 4],
                    &[2.; 4][..weights],
                    &mut unchanged,
                    positions,
                    &SerialPlanes
                )
                .is_err()
            );
            assert_eq!(unchanged, [0.3; 4]);
        }
    }

    #[test]
    fn joined_pointwise_matches_materialized_channels_and_rejects_partial_planes() {
        use super::{Conv2d, Image, Layer, SerialPlanes};
        for width in [1, 7, 8, 49] {
            let image = Image {
                channels: 7,
                height: 1,
                width,
            };
            let input: Vec<_> = (0..image.elements().unwrap())
                .map(|i| ((i * 17 % 23) as f32 - 10.0) / 7.0)
                .collect();
            for channels in [1, 3] {
                let shape = Conv2d::new(image, channels, [1; 2], [1; 2], [0; 2], 1).unwrap();
                let w: Vec<_> = (0..shape.weight_elements())
                    .map(|i| (i as f32 - 7.0) / 11.0)
                    .collect();
                let bias = [-0.35, 0.2, 1.7];
                let layer = Layer::fp32(shape, &w, &bias[..channels], true).unwrap();
                let mut whole = std::vec![0.; channels * width];
                layer.run(&input, &mut whole).unwrap();
                let mut actual = whole.clone();
                for split in 1..image.channels {
                    let (left, right) = input.split_at(split * width);
                    actual.fill(f32::NAN);
                    layer
                        .project_joined(left, right, &mut actual, &SerialPlanes)
                        .unwrap();
                    assert!(
                        actual
                            .iter()
                            .zip(&whole)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                assert!(
                    layer
                        .project_joined(&input[..1], &input[2..], &mut actual, &SerialPlanes)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn packed_fp32_bands_match_a_whole_grouped_convolution() {
        use super::{Conv2d, Image, Layer, SerialPlanes};
        let input = Image {
            channels: 4,
            height: 5,
            width: 7,
        };
        for (kernel, stride, pad) in [(3, 1, 1), (3, 2, 1), (1, 1, 0), (1, 1, 3)] {
            let shape = Conv2d::new(input, 6, [kernel; 2], [stride; 2], [pad; 2], 2).unwrap();
            let weights: Vec<_> = (0..shape.weight_elements())
                .map(|i| (i % 11) as f32 * 0.125 - 0.7)
                .collect();
            let bias = [-1., -0.5, 0., 0.25, 0.75, 2.];
            let layer = Layer::fp32(shape, &weights, &bias, true).unwrap();
            let values: Vec<_> = (0..input.elements().unwrap())
                .map(|i| (i % 13) as f32 - 4.)
                .collect();
            let dst = shape.output();
            let mut whole = std::vec![0.; dst.elements().unwrap()];
            layer.run(&values, &mut whole).unwrap();
            for first in 0..dst.height {
                for end in (first + 1)..=dst.height {
                    let rows = first..end;
                    let needed = shape.input_rows(rows.clone()).unwrap();
                    let mut slab = Vec::new();
                    for plane in values.chunks_exact(input.height * input.width) {
                        slab.extend_from_slice(
                            &plane[needed.start * input.width..needed.end * input.width],
                        );
                    }
                    let mut band = std::vec![0.; dst.channels * rows.len() * dst.width];
                    layer
                        .run_band_scheduled(&slab, rows, &mut band, &SerialPlanes)
                        .unwrap();
                    for (plane, actual) in whole
                        .chunks_exact(dst.height * dst.width)
                        .zip(band.chunks_exact((end - first) * dst.width))
                    {
                        assert_eq!(actual, &plane[first * dst.width..end * dst.width]);
                    }
                }
            }
            assert!(shape.input_rows(dst.height..dst.height).is_err());
            assert!(shape.input_rows(0..dst.height + 1).is_err());
            assert!(
                layer
                    .run_band_scheduled(&values, 0..1, &mut [], &SerialPlanes)
                    .is_err()
            );
        }
    }

    #[test]
    fn one_output_pointwise_ranges_read_the_full_input_plane_stride() {
        use super::{Conv2d, Layer, PlaneExecutor, PlaneJob, Schedule};
        use crate::Image;
        struct ReverseHalves;
        impl PlaneExecutor for ReverseHalves {
            fn for_each(
                &self,
                _: &mut [f32],
                _: usize,
                _: usize,
                _: &mut dyn FnMut(),
                _: &PlaneJob<'_>,
            ) {
                panic!("single-channel projection should schedule pixel ranges");
            }
            fn for_ranges(
                &self,
                out: &mut [f32],
                _: usize,
                tick: &mut dyn FnMut(),
                job: &PlaneJob<'_>,
            ) {
                tick();
                let mid = out.len() / 2;
                let (left, right) = out.split_at_mut(mid);
                job(mid, right);
                if mid > 0 {
                    job(0, left);
                }
            }
        }
        for width in [1, 13, 14, 29, 56, 57] {
            let channels = 17;
            let shape = Conv2d::new(
                Image {
                    channels,
                    height: 3,
                    width,
                },
                1,
                [1; 2],
                [1; 2],
                [0; 2],
                1,
            )
            .unwrap();
            let x: Vec<_> = (0..3 * width * channels)
                .map(|i| (i as f32 % 29. - 15.) / 11.)
                .collect();
            let w: Vec<_> = (0..channels).map(|i| (i as f32 % 7. - 3.) / 5.).collect();
            for silu in [false, true] {
                let layer = Layer::fp32(shape, &w, &[-1.25], silu).unwrap();
                let mut expected = std::vec![0.; 3*width];
                let mut actual = expected.clone();
                layer.run(&x, &mut expected).unwrap();
                layer
                    .run_with(
                        &x,
                        &mut actual,
                        &mut Schedule {
                            executor: &ReverseHalves,
                            checkpoint: &mut || {},
                        },
                    )
                    .unwrap();
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }

    #[test]
    fn pointwise_adds_to_existing_pixels_in_channel_order() {
        for channels in [1, 3, 4, 17, 232] {
            let weights: Vec<_> = (0..channels)
                .map(|i| ((37 * i % 19) as f32 - 9.) / 7.)
                .collect();
            for plane in [
                7, 13, 14, 15, 48, 49, 50, 100, 391, 392, 393, 400, 1600, 3136,
            ] {
                let input: Vec<_> = (0..channels * plane)
                    .map(|i| ((13 * i % 71) as f32 - 35.) / 23.)
                    .collect();
                let mut output: Vec<_> = (0..plane).map(|i| (i as f32 - 16.) / 3.).collect();
                let mut expected = output.clone();
                for (p, sum) in expected.iter_mut().enumerate() {
                    for (c, w) in weights.iter().enumerate() {
                        let sample = input[c * plane + p];
                        #[cfg(feature = "pointwise-fma")]
                        {
                            *sum = w.mul_add(sample, *sum);
                        }
                        #[cfg(not(feature = "pointwise-fma"))]
                        {
                            *sum += w * sample;
                        }
                    }
                }
                add_pointwise(&mut output, &weights, &input);
                for (actual, want) in output.iter().zip(expected) {
                    assert_eq!(actual.to_bits(), want.to_bits());
                }
            }
        }
    }

    #[test]
    fn pointwise_cancellation_exposes_the_selected_rounding() {
        let x = 1.0 + f32::EPSILON;
        let w = 1.0 - f32::EPSILON;
        let expected = if cfg!(feature = "pointwise-fma") {
            -(f32::EPSILON * f32::EPSILON)
        } else {
            0.0
        };
        for width in [8, 14, 49] {
            let mut dst = [-1.; 49];
            add_pointwise(&mut dst[..width], &[w], &[x; 49][..width]);
            assert!(
                dst[..width]
                    .iter()
                    .all(|v| v.to_bits() == expected.to_bits())
            );
        }
    }
}
