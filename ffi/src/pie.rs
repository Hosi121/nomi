//! ESP-IDF supplies the chip's short PIE multiply-accumulate entry point.
use nomi::qgraph::{BlockKernel, Lookup};
#[cfg(target_arch = "xtensa")]
mod s3;

pub struct Pie;

#[repr(C)]
struct SmallStrip {
    input: *const i8,
    pitch: usize,
    step: usize,
    output: *mut i8,
    end: *mut i8,
    output_gap: usize,
}

#[repr(C, align(16))]
struct Aligned([u32; 16]);

unsafe extern "C" {
    fn nomi_lut16(bank: *const u8, input: *const i8, out: *mut i8, blocks: usize, column: u32);
    fn nomi_sum16(sums: *mut u32, input: *const i8, stride: usize, pixels: usize);
    fn nomi_copy_rows(
        input: *const i8,
        out: *mut i8,
        rows: usize,
        vectors: usize,
        input_stride: usize,
        output_stride: usize,
    );
    fn nomi_add_i8(left: *const i8, right: *const i8, out: *mut i8, blocks: usize);
    fn nomi_max_i8(left: *const i8, right: *const i8, out: *mut i8, blocks: usize);
    fn nomi_rgb_strip16(param: &Projection, strip: &SmallStrip, w: *const i8);
    fn nomi_8in_strip16(param: &Projection, strip: &SmallStrip, w: *const i8);
    fn nomi_16in_strip8(param: &Projection, strip: &SmallStrip, w: *const i8);
    fn nomi_dense16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_join16(param: &Projection, inputs: *mut Segment, weights: *const i8, out: *mut i8);
    fn nomi_prefix16(param: &Projection, x: *const i8, w: *const i8, partial: *mut u32);
    fn nomi_point8in_strip16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_point_partial16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_point_strip16(
        param: &Projection,
        x: *const i8,
        w: *const i8,
        out: *mut i8,
        pixels: usize,
    );
    fn nomi_strip16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_depth3_strip16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_depth_strip16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_requant16(sums: *const i32, shifts: *const i8, out: *mut i8);
    fn nomi_mac16(scratch: *mut u32, x: *const i8, w: *const i8, tiles: usize);
}

// P4 indexes aligned words. S3 indexes compact byte tables after flipping
// the vector sign bits in one instruction.
fn native_lookup(table: Lookup<'_>) -> Option<(*const u8, u32)> {
    #[cfg(target_arch = "riscv32")]
    {
        table
            .word_bank()
            .filter(|(bank, _)| bank.as_ptr() as usize & 15 == 0)
            .map(|(bank, column)| (bank.as_ptr(), u32::from(column)))
    }
    #[cfg(target_arch = "xtensa")]
    {
        table.compact().map(|bytes| (bytes.as_ptr(), 0))
    }
}

impl BlockKernel for Pie {
    fn lookup(&self, table: Lookup<'_>, x: &[i8], out: &mut [i8]) -> bool {
        let Some((bank, column)) = native_lookup(table) else {
            return false;
        };
        if x.len() != out.len()
            || x.len() < 16
            || (out.as_ptr() as usize | x.as_ptr() as usize) & 15 != 0
        {
            return false;
        }
        let bulk = x.len() / 16 * 16;
        // The backend accepts only a complete table in its native layout.
        unsafe { nomi_lut16(bank, x.as_ptr(), out.as_mut_ptr(), bulk / 16, column) };
        for (o, &v) in out[bulk..].iter_mut().zip(&x[bulk..]) {
            *o = table.apply(v);
        }
        true
    }
    fn copy_rows(
        &self,
        x: &[i8],
        out: &mut [i8],
        rows: usize,
        width: usize,
        strides: [usize; 2],
    ) -> bool {
        let [read, write] = strides;
        let fits = |len: usize, stride: usize| {
            width <= len && width <= stride && rows - 1 <= (len - width) / stride
        };
        if rows == 0
            || width == 0
            || width > 128
            || (x.as_ptr() as usize | out.as_ptr() as usize | width | read | write) & 15 != 0
            || !fits(x.len(), read)
            || !fits(out.len(), write)
        {
            return false;
        }
        // The input and output are disjoint, all vectors are aligned, and each
        // stride advances to a distinct row. The final access fits both slices.
        unsafe {
            nomi_copy_rows(x.as_ptr(), out.as_mut_ptr(), rows, width / 16, read, write);
        }
        true
    }
    fn add(&self, a: &[i8], b: &[i8], out: &mut [i8]) -> bool {
        if a.len() != out.len()
            || b.len() != out.len()
            || out.len() < 16
            || (a.as_ptr() as usize | b.as_ptr() as usize | out.as_ptr() as usize) & 15 != 0
        {
            return false;
        }
        let bulk = out.len() / 16 * 16;
        // The kernel accesses exactly bulk bytes from each aligned slice.
        unsafe {
            nomi_add_i8(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), bulk / 16);
        }
        for ((o, &l), &r) in out[bulk..].iter_mut().zip(&a[bulk..]).zip(&b[bulk..]) {
            *o = l.saturating_add(r);
        }
        true
    }
    fn sum_channels(&self, input: &[i8], stride: usize, sums: &mut [i32; 16]) -> bool {
        if stride == 0
            || !stride.is_multiple_of(16)
            || input.len() < 16
            || !(input.len() - 16).is_multiple_of(stride)
            || !(input.as_ptr() as usize).is_multiple_of(16)
        {
            return false;
        }
        let pixels = (input.len() - 16) / stride + 1;
        // Up to 4096 signed bytes fit exactly in every S3 20-bit lane.
        if pixels > 4096 {
            return false;
        }
        #[cfg(target_arch = "xtensa")]
        let mut raw = core::mem::MaybeUninit::<s3::Packed>::uninit();
        #[cfg(target_arch = "riscv32")]
        let mut raw = core::mem::MaybeUninit::<Aligned>::uninit();
        // Every load covers one checked group of sixteen adjacent channels.
        unsafe { nomi_sum16(raw.as_mut_ptr().cast(), input.as_ptr(), stride, pixels) };
        let raw = unsafe { raw.assume_init_ref() };
        for (i, s) in sums.iter_mut().enumerate() {
            #[cfg(target_arch = "xtensa")]
            {
                *s = raw.lane(i);
            }
            #[cfg(target_arch = "riscv32")]
            {
                *s = raw.0[i] as i32;
            }
        }
        true
    }

    fn max_assign(&self, out: &mut [i8], input: &[i8]) -> bool {
        if out.len() != input.len()
            || out.len() < 16
            || !out.len().is_multiple_of(16)
            || (out.as_ptr() as usize | input.as_ptr() as usize) & 15 != 0
        {
            return false;
        }
        // Each pair of source vectors is loaded before the in-place write.
        unsafe {
            nomi_max_i8(
                out.as_ptr(),
                input.as_ptr(),
                out.as_mut_ptr(),
                out.len() / 16,
            );
        }
        true
    }

    fn convolve(&self, block: &nomi::qgraph::ConvBlock<'_>, out: &mut [i8]) -> bool {
        if !block.supports_aligned_strips(out) {
            return false;
        }
        let half_vector = block.filter_geometry()[2] % 16 == 8;
        #[cfg(target_arch = "xtensa")]
        let projection = {
            let sources = [block.input_band(out.len())];
            // The lane range scanner assumes whole 16-byte input pixels.
            let measured = (!block.is_depthwise() && !half_vector)
                .then_some((block.range_cache, &sources[..]));
            let signed = || s3::projection_bias(&block.channels, measured);
            let energy = || s3::energy_bias(block, sources[0]);
            let bias = if block.energy_limit.is_some()
                && matches!(block.filter_geometry(), [1, 1, _])
                || matches!(block.filter_geometry(), [3, 3, c] if c >= 128)
            {
                energy().or_else(signed)
            } else {
                signed().or_else(energy)
            };
            bias.map(|bias| Projection::with_bias(&block.channels, bias))
        };
        #[cfg(target_arch = "riscv32")]
        let projection = Projection::new(&block.channels, None);
        let Some(mut params) = projection else {
            return false;
        };
        let depthwise = block.is_depthwise();
        block.visit_strips(out, |strip, dest| {
            params.rows = strip.rows as u32;
            params.tiles = if depthwise {
                strip.columns
            } else {
                strip.columns * (strip.input_channels / 16)
            } as u32;
            params.input_row_stride = strip.input_row_stride as u32;
            params.weight_row_stride = strip.weight_row_stride as u32;
            params.channels = strip.input_channels as u32;
            params.input_step = strip.input_pixel_stride as u32;
            params.output_gap = (strip.output_pixel_stride - 16) as u32;
            params.output_end = dest.as_ptr_range().end;
            // The strip ends exactly after the last sixteen output lanes.
            // Each step starts at the same clipped filter geometry.
            unsafe {
                if depthwise {
                    let kernel = if strip.rows == 3
                        && strip.columns == 3
                        && strip.weight_row_stride == 48
                        && params.lookup.is_null()
                    {
                        nomi_depth3_strip16
                    } else {
                        nomi_depth_strip16
                    };
                    kernel(
                        &params,
                        strip.input.as_ptr(),
                        strip.weights.as_ptr(),
                        dest.as_mut_ptr(),
                    );
                } else if half_vector {
                    nomi_point8in_strip16(
                        &params,
                        strip.input.as_ptr(),
                        strip.weights.as_ptr(),
                        dest.as_mut_ptr(),
                    );
                } else if strip.rows == 1 {
                    nomi_point_strip16(
                        &params,
                        strip.input.as_ptr(),
                        strip.weights.as_ptr(),
                        dest.as_mut_ptr(),
                        strip.pixels,
                    );
                } else {
                    // The dense row loop consumes all visited input and weight
                    // vectors. Advance only across the gap to the next row.
                    let row_bytes = (strip.columns * strip.input_channels) as u32;
                    // After the last load, the cursor points just past the last
                    // row. Overlapping windows need a negative correction.
                    let consumed = (params.rows - 1) * params.input_row_stride + row_bytes;
                    params.input_step = params.input_step.wrapping_sub(consumed);
                    params.input_row_stride -= row_bytes;
                    params.weight_row_stride -= row_bytes * 16;
                    nomi_strip16(
                        &params,
                        strip.input.as_ptr(),
                        strip.weights.as_ptr(),
                        dest.as_mut_ptr(),
                    );
                }
            }
            if let Some(table) = block.channels.lut.filter(|_| params.needs_software_lut()) {
                for cell in dest.chunks_mut(strip.output_pixel_stride) {
                    for v in &mut cell[..16] {
                        *v = table.apply(*v);
                    }
                }
            }
        })
    }

    fn gathered(&self, block: &nomi::qgraph::GatheredBlock<'_>, out: &mut [i8]) -> bool {
        let weights = block.channels.weights;
        if weights.as_ptr() as usize & 15 != 0 {
            return false;
        }
        if block.channels.lut.is_none_or(Lookup::is_relu)
            && let Some(band) = block.pointwise_band(out)
        {
            let cache = nomi::qgraph::RangeCache::new();
            let sources = [band.input];
            if let Some(mut params) = Projection::new(&block.channels, Some((&cache, &sources))) {
                params.tiles = (band.input_channels / 16) as u32;
                params.input_step = band.input_channels as u32;
                params.channels = band.lanes as u32;
                params.output_gap = (band.output_stride - band.lanes) as u32;
                params.output_end = band.output.as_ptr_range().end;
                // The padded filter has sixteen weights per tap. Each pixel
                // stores only the eight or sixteen channels owned by this block.
                unsafe {
                    nomi_point_partial16(
                        &params,
                        band.input.as_ptr(),
                        weights.as_ptr(),
                        band.output.as_mut_ptr(),
                    )
                };
                return true;
            }
        }
        let Some(mut params) = Projection::new(&block.channels, None) else {
            return false;
        };
        params.rows = 1;
        params.tiles = (weights.len() / 256) as u32;
        #[repr(align(16))]
        struct Lanes([i8; 16]);
        let mut result = Lanes([0; 16]);
        block.visit_with_strided_strips(
            out,
            |region, inputs, stride, cells| {
                let lanes = if inputs == 16 { 8 } else { 16 };
                let strip = SmallStrip {
                    input: region.input.as_ptr().wrapping_add(region.offset),
                    pitch: region.pitch,
                    step: region.step,
                    output: cells.as_mut_ptr(),
                    end: cells.as_mut_ptr_range().end,
                    output_gap: stride - lanes,
                };
                // Geometry covers both aligned loads in the original allocation.
                unsafe {
                    let kernel = match inputs {
                        3 => nomi_rgb_strip16,
                        8 => nomi_8in_strip16,
                        16 => nomi_16in_strip8,
                        _ => return false,
                    };
                    kernel(&params, &strip, weights.as_ptr());
                }
                if let Some(table) = block.channels.lut.filter(|_| params.needs_software_lut()) {
                    for cell in cells.chunks_mut(stride) {
                        for v in &mut cell[..lanes] {
                            *v = table.apply(*v);
                        }
                    }
                }
                true
            },
            |patch, cell| {
                // Each packed tap supplies 16 aligned weights and the output has
                // room for all sixteen lanes, including unused classifier lanes.
                unsafe {
                    nomi_dense16(
                        &params,
                        patch.as_ptr(),
                        weights.as_ptr(),
                        result.0.as_mut_ptr(),
                    );
                }
                if let Some(table) = block.channels.lut.filter(|_| params.needs_software_lut()) {
                    for (v, &lane) in cell.iter_mut().zip(&result.0) {
                        *v = table.apply(lane);
                    }
                } else {
                    cell.copy_from_slice(&result.0[..cell.len()]);
                }
            },
        );
        true
    }

    fn joined_pointwise(&self, block: &nomi::qgraph::JoinedBlock<'_>, out: &mut [i8]) -> bool {
        let parts = block.sources.len();
        let oc = block.output_channels;
        let Some(mut segments) = joined_segments(block, out, None) else {
            return false;
        };
        let Some(mut params) =
            Projection::new(&block.channels, Some((block.range_cache, block.sources)))
        else {
            return false;
        };
        params.rows = parts as u32;
        // Three single-tile residual branches can keep their cursors in registers.
        params.tiles = u32::from(block.input_channels == [16, 16, 16]);
        params.output_gap = (oc - 16) as u32;
        // Keep the legacy scalar activation close to its producer. A fused
        // projection can follow the segment cursors across this entire band.
        let chunk = if block.channels.lut.is_some() && params.needs_software_lut() {
            oc.saturating_mul(32)
        } else {
            out.len().max(1)
        };
        for group in out.chunks_mut(chunk) {
            let end = group.len() - oc + block.base + 16;
            let cells = &mut group[block.base..end];
            params.output_end = cells.as_ptr_range().end;
            // Each segment cursor advances by one pixel after its last input
            // vector. All writes remain inside these validated destination lanes.
            unsafe {
                nomi_join16(
                    &params,
                    segments.as_mut_ptr(),
                    block.channels.weights.as_ptr(),
                    cells.as_mut_ptr(),
                );
            }
            if let Some(table) = block.channels.lut.filter(|_| params.needs_software_lut()) {
                for cell in cells.chunks_mut(oc) {
                    for v in &mut cell[..16] {
                        *v = table.apply(*v);
                    }
                }
            }
        }
        true
    }

    fn joined_nearest(
        &self,
        block: &nomi::qgraph::JoinedBlock<'_>,
        low: usize,
        width: usize,
        out: &mut [i8],
    ) -> bool {
        if block.sources.len() != 2 || low > 1 || width < 2 || !width.is_multiple_of(2) {
            return false;
        }
        let Some(segments) = joined_segments(block, out, Some(low)) else {
            return false;
        };
        let oc = block.output_channels;
        let pixels = out.len() / oc;
        if !pixels.is_multiple_of(width) || !(pixels / width).is_multiple_of(2) {
            return false;
        }
        let sources = block.sources;
        let channels = block.input_channels;
        let high = 1 - low;
        let Some(mut prefix) = Projection::new(&block.channels, Some((block.range_cache, sources)))
        else {
            return false;
        };
        prefix.tiles = segments[low].tiles;
        let mut fine = prefix;
        fine.input_step = channels[high] as u32;
        fine.output_gap = (oc - 16) as u32;
        fine.tiles = segments[high].tiles;
        let (left, right) = block.channels.weights.split_at(channels[0] * 16);
        let filters = [left, right];
        for (p, coarse) in sources[low].chunks_exact(channels[low]).enumerate() {
            // All products are covered by the same prefix bound, independent of
            // source order. Keep the unrounded QACC layout between the two calls.
            unsafe {
                nomi_prefix16(
                    &prefix,
                    coarse.as_ptr(),
                    filters[low].as_ptr(),
                    fine.bias.as_mut_ptr(),
                )
            };
            let half_width = width / 2;
            let top = (p / half_width) * 2 * width + (p % half_width) * 2;
            for pixel in [top, top + width] {
                let input = &sources[high][pixel * channels[high]..];
                let cells = &mut out[pixel * oc + block.base..][..oc + 16];
                fine.output_end = cells.as_ptr_range().end;
                unsafe {
                    nomi_point_strip16(
                        &fine,
                        input.as_ptr(),
                        filters[high].as_ptr(),
                        cells.as_mut_ptr(),
                        2,
                    )
                };
                if let Some(table) = block.channels.lut.filter(|_| fine.needs_software_lut()) {
                    for cell in cells.chunks_mut(oc) {
                        for v in &mut cell[..16] {
                            *v = table.apply(*v);
                        }
                    }
                }
            }
        }
        true
    }

    #[cfg(target_arch = "riscv32")]
    #[inline]
    fn requantize(
        &self,
        sums: &[i32; 16],
        shifts: &[i8; 16],
        rounding: nomi::quant::Rounding,
        out: &mut [i8; 16],
    ) -> bool {
        if rounding != nomi::quant::Rounding::HalfEven
            || (sums.as_ptr() as usize | shifts.as_ptr() as usize | out.as_ptr() as usize) & 15 != 0
        {
            return false;
        }
        // All three slices are 16-byte aligned with the exact lengths used by PIE.
        unsafe { nomi_requant16(sums.as_ptr(), shifts.as_ptr(), out.as_mut_ptr()) };
        true
    }
    #[inline]
    fn accumulate(&self, sums: &mut [i32; 16], x: &[i8], weights: &[i8]) -> bool {
        self.accumulate_bounded(sums, x, weights, 1)
    }
    #[cfg(target_arch = "xtensa")]
    fn tile_limit(&self, weights: &[i8]) -> usize {
        nomi::qgraph::s3_tile_limit(weights)
    }
    #[cfg(target_arch = "xtensa")]
    fn input_tile_limit(&self, input: &[i8]) -> Option<usize> {
        // Every prefix of one 16-tap tile has magnitude <= 128 * sum(abs(x)).
        // The same pixel feeds all output filters. Scan its channels once.
        let max_sum = input
            .chunks(16)
            .map(|tile| {
                tile.iter()
                    .map(|v| usize::from(v.unsigned_abs()))
                    .sum::<usize>()
            })
            .max()?;
        Some((524287 / 128) / max_sum.max(1))
    }
    #[inline]
    fn accumulate_bounded(
        &self,
        sums: &mut [i32; 16],
        x: &[i8],
        weights: &[i8],
        _limit: usize,
    ) -> bool {
        if x.is_empty()
            || !x.len().is_multiple_of(16)
            || x.len().checked_mul(16) != Some(weights.len())
            || (x.as_ptr() as usize | weights.as_ptr() as usize) & 15 != 0
        {
            return false;
        }
        #[cfg(target_arch = "xtensa")]
        let mut raw = Aligned([0; 16]);
        #[cfg(target_arch = "xtensa")]
        for (index, tile) in x.chunks(_limit.clamp(1, 4095) * 16).enumerate() {
            let start = index * _limit.clamp(1, 4095) * 256;
            // Each call reads tile.len() inputs and 16 times as many weights.
            unsafe {
                nomi_mac16(
                    raw.0.as_mut_ptr(),
                    tile.as_ptr(),
                    weights[start..].as_ptr(),
                    tile.len() / 16,
                )
            };
            for (half, out) in raw.0.chunks_exact(8).zip(sums.chunks_exact_mut(8)) {
                for (i, s) in out.iter_mut().enumerate() {
                    let bit = i * 20;
                    let word = bit / 32;
                    let shift = bit % 32;
                    let mut v = half[word] >> shift;
                    if shift > 12 {
                        v |= half[word + 1] << (32 - shift);
                    }
                    *s += ((v << 12) as i32) >> 12;
                }
            }
        }
        #[cfg(target_arch = "riscv32")]
        {
            // The graph checks the signed 32-bit bound including bias. Keep the
            // running sums in QACC instead of adding a spilled partial in Rust.
            let run = |dst: *mut u32| unsafe {
                nomi_mac16(dst, x.as_ptr(), weights.as_ptr(), x.len() / 16);
            };
            if sums.as_ptr() as usize & 15 == 0 {
                run(sums.as_mut_ptr().cast());
            } else {
                let mut aligned = Aligned(sums.map(|s| s as u32));
                run(aligned.0.as_mut_ptr());
                *sums = aligned.0.map(|v| v as i32);
            }
        }
        true
    }
}

// Validate aligned per-pixel spans and assign the native tile count for each
// source. A nearest-neighbour source supplies one pixel per four destinations.
fn joined_segments(
    block: &nomi::qgraph::JoinedBlock<'_>,
    out: &[i8],
    low: Option<usize>,
) -> Option<[Segment; 4]> {
    let parts = block.sources.len();
    let oc = block.output_channels;
    if !(2..=4).contains(&parts)
        || oc == 0
        || !oc.is_multiple_of(16)
        || !out.len().is_multiple_of(oc)
        || block.base.checked_add(16).is_none_or(|end| end > oc)
        || (out.get(block.base..)?.as_ptr() as usize | block.channels.weights.as_ptr() as usize)
            & 15
            != 0
        || block.input_channels.len() != parts
    {
        return None;
    }
    let pixels = out.len() / oc;
    let mut segments = [Segment {
        input: core::ptr::null(),
        tiles: 0,
    }; 4];
    let mut expected_weights = 0usize;
    for (i, ((dest, &source), &n)) in segments
        .iter_mut()
        .zip(block.sources)
        .zip(block.input_channels)
        .enumerate()
    {
        if n == 0
            || !n.is_multiple_of(16)
            || source.as_ptr() as usize & 15 != 0
            || n.checked_mul(if low == Some(i) { pixels / 4 } else { pixels }) != Some(source.len())
        {
            return None;
        }
        let Some(total) = n
            .checked_mul(16)
            .and_then(|len| expected_weights.checked_add(len))
        else {
            return None;
        };
        expected_weights = total;
        *dest = Segment {
            input: source.as_ptr(),
            tiles: (n / 16) as u32,
        };
    }
    if block.channels.weights.len() != expected_weights {
        return None;
    }
    Some(segments)
}

// The assembler offsets are checked below. Bias and shifts stay aligned even
// when the caller's model contains unaligned or partial parameter banks.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Projection {
    bias: [u32; 16],
    shifts: [i8; 16],
    rows: u32,
    tiles: u32,
    // Dense multi-row strips step from the end of the consumed row.
    // Depthwise strips and single-pixel projections step from its start.
    input_row_stride: u32,
    weight_row_stride: u32,
    channels: u32,
    // Dense multi-row strips step from the last load to the next window.
    input_step: u32,
    output_gap: u32,
    output_end: *const i8,
    lookup: *const u8,
    column: u32,
}

const _: () = {
    assert!(core::mem::offset_of!(Projection, shifts) == 64);
    assert!(core::mem::offset_of!(Projection, rows) == 80);
    assert!(core::mem::offset_of!(Projection, tiles) == 84);
    assert!(core::mem::offset_of!(Projection, input_row_stride) == 88);
    assert!(core::mem::offset_of!(Projection, weight_row_stride) == 92);
    assert!(core::mem::offset_of!(Projection, channels) == 96);
    assert!(core::mem::offset_of!(Projection, input_step) == 100);
    assert!(core::mem::offset_of!(Projection, output_gap) == 104);
    assert!(core::mem::offset_of!(Projection, output_end) == 108);
    assert!(core::mem::offset_of!(Projection, lookup) == 112);
    assert!(core::mem::offset_of!(Projection, column) == 116);
};

impl Projection {
    fn new(
        block: &nomi::qgraph::ChannelBlock<'_>,
        _measured: Option<(&nomi::qgraph::RangeCache, &[&[i8]])>,
    ) -> Option<Self> {
        #[cfg(target_arch = "riscv32")]
        let bias = {
            if block.rounding != nomi::quant::Rounding::HalfEven
                || block.shifts.iter().any(|&s| !(0..=31).contains(&s))
            {
                return None;
            }
            block.bias.map(|b| b as u32)
        };
        #[cfg(target_arch = "xtensa")]
        let bias = s3::projection_bias(block, _measured)?;
        Some(Self::with_bias(block, bias))
    }

    const RELU: u32 = 4;

    fn needs_software_lut(&self) -> bool {
        self.lookup.is_null() && self.column != Self::RELU
    }

    fn with_bias(block: &nomi::qgraph::ChannelBlock<'_>, bias: [u32; 16]) -> Self {
        // Columns 0..3 select a byte in a P4 table. A null pointer with
        // column 4 requests signed vector max with zero on either ISA.
        let (lookup, column) = if block.lut.is_some_and(Lookup::is_relu) {
            (core::ptr::null(), Self::RELU)
        } else {
            block
                .lut
                .and_then(native_lookup)
                .unwrap_or((core::ptr::null(), 0))
        };
        Self {
            bias,
            shifts: *block.shifts,
            rows: 0,
            tiles: 0,
            input_row_stride: 0,
            weight_row_stride: 0,
            channels: 0,
            input_step: 0,
            output_gap: 0,
            output_end: core::ptr::null(),
            lookup,
            column,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Segment {
    input: *const i8,
    tiles: u32,
}
const _: () = assert!(core::mem::size_of::<Segment>() == 8);
