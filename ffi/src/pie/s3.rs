use super::{Pie, Projection, nomi_dense16};
use core::mem::MaybeUninit;
use nomi::qgraph::{
    BlockKernel, ChannelBlock, ConvBlock, JoinedBlock, LaneBounds, RangeCache, rounded_bias,
};
use nomi::quant::{Requant, Rounding};

// Each half of QACC is 160 bits. The uninitialized bytes between halves
// are alignment padding, never read as integer values.
#[repr(C, align(16))]
struct Half([u32; 5]);
#[repr(C)]
pub(super) struct Packed([Half; 2]);
const _: () = assert!(core::mem::size_of::<Packed>() == 64);

impl Packed {
    #[inline(always)]
    pub(super) fn lane(&self, lane: usize) -> i32 {
        let words = &self.0[lane / 8].0;
        let bit = lane % 8 * 20;
        let offset = bit % 32;
        let mut v = words[bit / 32] >> offset;
        if offset > 12 {
            v |= words[bit / 32 + 1] << (32 - offset);
        }
        ((v << 12) as i32) >> 12
    }

    // Constant lane indices let the compiler fold the 20-bit offsets.
    #[inline(always)]
    pub(super) fn add_to(&self, sums: &mut [i32; 16]) {
        macro_rules! add {
            ($($i:literal),*) => { $(sums[$i] += self.lane($i);)* };
        }
        add!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    }
}

unsafe extern "C" {
    fn nomi_mac_suffix16(
        out: *mut Packed,
        input: *const i8,
        weights: *const i8,
        tiles: usize,
        suffix: *const i8,
        last_weights: *const i8,
    );
    fn nomi_range_i8(bounds: *mut LaneBounds, x: *const i8, blocks: usize);
    fn nomi_weight_sums(w: *const i8, taps: usize, stride: usize, output: *mut [Packed; 2]);
}

struct WeightSums {
    positive: [i32; 16],
    negative: [i32; 16],
}

impl WeightSums {
    fn collect(weights: &[i8], step: usize) -> Self {
        let mut result = Self {
            positive: [0; 16],
            negative: [0; 16],
        };
        // Taps are sixteen signed weights. Each pass sums at most 4096
        // values per lane (4096 * -128 is exactly representable in QACC).
        let mut first = 0;
        while first < weights.len() {
            let count = (weights.len() - first).div_ceil(step).min(4096);
            let mut raw = MaybeUninit::<[Packed; 2]>::uninit();
            // Caller selects aligned, full sixteen-weight rows. Striding
            // visits just the designated input channels, including the last row.
            unsafe {
                nomi_weight_sums(weights[first..].as_ptr(), count, step, raw.as_mut_ptr());
            }
            let [positive, negative] = unsafe { raw.assume_init_ref() };
            positive.add_to(&mut result.positive);
            negative.add_to(&mut result.negative);
            first = first.saturating_add(count * step);
        }
        result
    }

    fn fits(&self, bias: &[i32; 16], lo: i8, hi: i8) -> bool {
        let lo = i64::from(lo);
        let hi = i64::from(hi);
        (0..16).all(|j| {
            let (p, n, b) = (
                i64::from(self.positive[j]),
                i64::from(self.negative[j]),
                i64::from(bias[j]),
            );
            b + p * lo + n * hi >= -524288 && b + p * hi + n * lo <= 524287
        })
    }
}

fn initial_bias(block: &ChannelBlock<'_>) -> Option<([i32; 16], [u32; 16])> {
    let s = block.shifts[0];
    if block.rounding != Rounding::HalfUp
        || !(0..=19).contains(&s)
        || block.shifts.iter().any(|&v| v != s)
    {
        return None;
    }
    rounded_bias(block.bias, s as u8)
}

// Select the accumulator once per filter block, outside the hot strip visitor.
#[inline(never)]
pub(super) fn convolution_bias(
    block: &ConvBlock<'_>,
    output_bytes: usize,
    half_vector: bool,
) -> Option<[u32; 16]> {
    let geometry = block.filter_geometry();
    if block.energy_limit == Some(u32::MAX) {
        // An unconditional proof, or a limit covering all u32 energies.
        // Even a legacy pointwise limit halved for mixed signs covers
        // i32::MAX, the checked worst-case sum of squared input bytes.
        return initial_bias(&block.channels).map(|(_, packed)| packed);
    }
    let sources = [block.input_band(output_bytes)];
    // The lane range scanner assumes whole 16-byte input pixels.
    let measured =
        (!block.is_depthwise() && !half_vector).then_some((block.range_cache, &sources[..]));
    let signed = || projection_bias(&block.channels, measured);
    let energy = || energy_bias(block, sources[0]);
    if block.energy_limit.is_some() && matches!(geometry, [1, 1, _])
        || matches!(geometry, [3, 3, c] if c >= 128)
    {
        energy().or_else(signed)
    } else {
        signed().or_else(energy)
    }
}

fn lane_bounds<'a>(cache: &'a RangeCache, sources: &[&[i8]]) -> &'a LaneBounds {
    cache.get_or_init(|| {
        let mut extrema = LaneBounds::default();
        for &source in sources {
            // Native dense projections accept aligned, whole 16-channel pixels.
            unsafe {
                nomi_range_i8(&mut extrema, source.as_ptr(), source.len() / 16);
            }
        }
        extrema
    })
}

// Eight-lane tails have no padding between taps. The normal weight scanner
// assumes sixteen weights per tap, so only use the shape bound here.
pub(super) fn partial_bias(block: &ConvBlock<'_>) -> Option<[u32; 16]> {
    let taps = block.channels.weights.len() / block.lanes();
    let (initial, packed) = initial_bias(&block.channels)?;
    short_filter_fits(&initial, taps).then_some(packed)
}

// Gathered patches can start at any channel modulo 16. Use only the global
// extrema of the whole band, including the zero used to clip border taps.
#[inline(never)]
pub(super) fn compact_bias(block: &ConvBlock<'_>, output_bytes: usize) -> Option<[u32; 16]> {
    let (initial, packed) = initial_bias(&block.channels)?;
    let weights = block.channels.weights;
    if short_filter_fits(&initial, weights.len() / 16) {
        return Some(packed);
    }
    let sums = WeightSums::collect(weights, 16);
    if sums.fits(&initial, -128, 127) {
        return Some(packed);
    }
    let input = block.input_band(output_bytes);
    let (lo, hi) = if !input.is_empty() && (input.as_ptr() as usize | input.len()) & 15 == 0 {
        let bounds = lane_bounds(block.range_cache, &[input]);
        (*bounds.low.iter().min()?, *bounds.high.iter().max()?)
    } else {
        input
            .iter()
            .fold((0, 0), |(lo, hi), &v| (v.min(lo), v.max(hi)))
    };
    sums.fits(&initial, lo, hi).then_some(packed)
}

fn short_filter_fits(initial: &[i32; 16], taps: usize) -> bool {
    taps < 32
        && initial
            .iter()
            .all(|b| b.unsigned_abs() <= 524287 - (taps as u32) * 16384)
}

// A single large input can invalidate the 20-bit bound of an entire
// gathered filter. Split at a vector boundary, add the two raw sums in
// i32 and apply the rounding and activation only once.
#[inline(never)]
pub(super) fn compact_parts(block: &ConvBlock<'_>, out: &mut [i8]) -> bool {
    let channels = &block.channels;
    let weights = channels.weights;
    let shift = channels.shifts[0];
    let taps = weights.len() / 16;
    let tiles = taps.div_ceil(16);
    // Both parts contain a complete vector. Use the small patch buffer
    // and include the final partial vector in the per-lane weight bound.
    if !(3..=14).contains(&tiles)
        || weights.as_ptr() as usize & 15 != 0
        || channels.rounding != Rounding::HalfUp
        || !(1..=19).contains(&shift)
        || channels.shifts.iter().any(|&s| s != shift)
        || tiles.div_ceil(2) > Pie.tile_limit(weights)
    {
        return false;
    }
    let split = tiles / 2;
    let tail = taps - (tiles - 1) * 16;
    let half = 1 << (shift - 1);
    if channels
        .bias
        .iter()
        .any(|&b| b > i32::MAX - half - taps as i32 * 16384)
    {
        return false;
    }
    let bias = channels.bias.map(|b| b + half);
    #[repr(align(16))]
    struct Vector([i8; 16]);
    let mut suffix = Vector([0; 16]);
    block.visit_compact_patches(out, |input, cell| {
        suffix.0[16 - tail..].copy_from_slice(&input[taps - tail..]);
        let mut first = MaybeUninit::<Packed>::uninit();
        let mut second = MaybeUninit::<Packed>::uninit();
        // The visitor supplies an aligned input with exactly `taps` elements.
        // The suffix reads the final sixteen rows, with all non-tail inputs
        // zeroed. Both stores initialize all ten words of Packed.
        let (left, right) = unsafe {
            super::nomi_mac16(
                first.as_mut_ptr().cast(),
                input.as_ptr(),
                weights.as_ptr(),
                split,
            );
            nomi_mac_suffix16(
                second.as_mut_ptr(),
                input[split * 16..].as_ptr(),
                weights[split * 256..].as_ptr(),
                tiles - 1 - split,
                suffix.0.as_ptr(),
                weights[weights.len() - 256..].as_ptr(),
            );
            (first.assume_init_ref(), second.assume_init_ref())
        };
        // Constant lane numbers turn the packed 20-bit extraction into
        // fixed shifts, including the values spanning two words.
        macro_rules! merge {
            ($($i:literal),*) => {
                [$(((bias[$i] + left.lane($i) + right.lane($i)) >> shift).clamp(-128, 127) as i8),*]
            };
        }
        let values = merge!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        if let Some(lut) = channels.lut {
            for (dest, v) in cell.iter_mut().zip(values) {
                *dest = lut.apply(v);
            }
        } else {
            cell.copy_from_slice(&values);
        }
    })
}

pub(super) fn projection_bias(
    block: &ChannelBlock<'_>,
    measured: Option<(&RangeCache, &[&[i8]])>,
) -> Option<[u32; 16]> {
    let (initial, packed) = initial_bias(block)?;
    // Every tap contributes at most 128² per lane. Short filters can be
    // certified before reading a single weight (in particular depthwise 3×3).
    let taps = block.weights.len() / 16;
    if short_filter_fits(&initial, taps) {
        return Some(packed);
    }
    let sums = WeightSums::collect(block.weights, 16);
    if sums.fits(&initial, -128, 127) {
        return Some(packed);
    }
    let (cache, sources) = measured?;
    let bounds = lane_bounds(cache, sources);
    let low = *bounds.low.iter().min()?;
    let high = *bounds.high.iter().max()?;
    if sums.fits(&initial, low, high) {
        return Some(packed);
    }
    let (mut lower, mut upper) = (initial, initial);
    for lane in 0..16 {
        let sums = WeightSums::collect(&block.weights[lane * 16..], 256);
        let lo = i32::from(bounds.low[lane]);
        let hi = i32::from(bounds.high[lane]);
        for j in 0..16 {
            let (p, n) = (sums.positive[j], sums.negative[j]);
            // Each class contains at most ceil(taps/16) signed byte weights.
            // The graph's checked INT32 dot bound keeps these products in range.
            lower[j] += p * lo + n * hi;
            upper[j] += p * hi + n * lo;
            if lower[j] < -524288 || upper[j] > 524287 {
                return None;
            }
        }
    }
    Some(packed)
}

unsafe extern "C" {
    fn nomi_pixel_energy(x: *const i8, pixels: usize, vectors: usize) -> u32;
    fn nomi_three_pixel_energy(x: *const i8, pixels: usize, vectors: usize) -> u32;
    fn nomi_weight_squares(w: *const i8, taps: usize, output: *mut Packed);
    fn nomi_checked_strip16(
        params: *const Projection,
        input: *const i8,
        weights: *const i8,
        dest: *mut i8,
    ) -> u32;
}

// A single bright row can exceed the whole-window budget. The compiler's
// bound uses the full filter norm, which also dominates every prefix of
// every clipped row. A tighter per-row bound may let us carry QACC across
// rows. Otherwise combine exact row sums in i32 and round only once.
#[inline(never)]
pub(super) fn spatial_parts(block: &ConvBlock<'_>, out: &mut [i8]) -> bool {
    let [3, 3, channels] = block.filter_geometry() else {
        return false;
    };
    let (Some(limit), Some(&energy)) = (block.energy_limit, block.energy_cache.get()) else {
        return false;
    };
    // energy_bias caches three times the maximum three-pixel sum of
    // squares. Do not divide a saturated result back into a row bound.
    if block.is_depthwise()
        || !channels.is_multiple_of(16)
        || limit == 0
        || energy == u32::MAX
        || energy / 3 > limit
    {
        return false;
    }
    let Some((bias, packed)) = initial_bias(&block.channels) else {
        return false;
    };
    let mut params = Projection::with_bias(&block.channels, packed);
    let shift = block.channels.shifts[0];
    // The first row starts with the rounded bias. Each subsequent row
    // starts with a signed 18-bit sum verified by nomi_checked_strip16.
    // Every prefix of a clipped row has at most the full row's norm.
    let reserve = bias.map(|v| v.abs().max(1 << 17));
    let checked = block
        .channels
        .weights
        .chunks_exact(3 * channels * 16)
        .all(|row| within_energy_budget(row, reserve, energy / 3));
    block.visit_batched_strips(out, |strip, dest| {
        let done = if checked {
            params.set_strip(&strip, dest, false);
            // The checked loop stops before an unsafe continuation. Its writes
            // are disjoint from all inputs, so retrying the entire run is safe.
            unsafe {
                nomi_checked_strip16(
                    &params,
                    strip.input.as_ptr(),
                    strip.weights.as_ptr(),
                    dest.as_mut_ptr(),
                ) != 0
            }
        } else if strip.columns == 3 {
            let mut energy = 0u32;
            let pixels = 3 + (strip.pixels - 1) * (strip.input_pixel_stride / channels);
            for row in 0..strip.rows {
                let input = &strip.input[row * strip.input_row_stride..][..pixels * channels];
                energy = energy.saturating_add(unsafe {
                    nomi_three_pixel_energy(input.as_ptr(), pixels, channels / 16)
                });
            }
            if energy <= limit {
                params.set_strip(&strip, dest, false);
                // Same validated dense geometry as the whole-band case.
                unsafe { params.dense_strip(&strip, dest) };
                true
            } else {
                false
            }
        } else {
            false
        };
        if done {
            if let Some(table) = block.channels.lut.filter(|_| params.needs_software_lut()) {
                for pixel in dest.chunks_mut(strip.output_pixel_stride) {
                    for v in &mut pixel[..16] {
                        *v = table.apply(*v);
                    }
                }
            }
            return;
        }
        let tiles = strip.columns * channels / 16;
        for (pixel, cell) in dest.chunks_mut(strip.output_pixel_stride).enumerate() {
            let mut sums = bias;
            for row in 0..strip.rows {
                let src = pixel * strip.input_pixel_stride + row * strip.input_row_stride;
                let w = row * strip.weight_row_stride;
                let mut raw = MaybeUninit::<Packed>::uninit();
                // The visitor supplies aligned vectors for the visible
                // columns. The kernel initializes both packed halves.
                let part = unsafe {
                    super::nomi_mac16(
                        raw.as_mut_ptr().cast(),
                        strip.input[src..].as_ptr(),
                        strip.weights[w..].as_ptr(),
                        tiles,
                    );
                    raw.assume_init_ref()
                };
                // Three 20-bit partials and the initial 20-bit bias fit
                // in i32.
                part.add_to(&mut sums);
            }
            for (dst, sum) in cell[..16].iter_mut().zip(sums) {
                let value = (sum >> shift).clamp(-128, 127) as i8;
                *dst = block.channels.lut.map_or(value, |lut| lut.apply(value));
            }
        }
    })
}

// A single high-energy pixel can prevent direct projection of a whole band.
// Reuse the compiler's certificate on each pixel, then on smaller consecutive
// groups of input vectors. Only the groups of exceptional pixels spill to i32.
#[inline(never)]
pub(super) fn pointwise_pixels(block: &ConvBlock<'_>, out: &mut [i8]) -> bool {
    let [1, 1, c] = block.filter_geometry() else {
        return false;
    };
    let Some(mut limit) = block.energy_limit else {
        return false;
    };
    if block.is_depthwise() || c < 32 || !c.is_multiple_of(16) || limit == 0 || out.is_empty() {
        return false;
    }
    let Some((_, packed)) = initial_bias(&block.channels) else {
        return false;
    };
    let bounds = lane_bounds(block.range_cache, &[block.input_band(out.len())]);
    if bounds.low.iter().any(|&v| v < 0) && bounds.high.iter().any(|&v| v > 0) {
        limit /= 2;
    }
    let mut params = Projection::with_bias(&block.channels, packed);
    params.rows = 1;
    params.tiles = (c / 16) as u32;
    let Ok(scale) = Requant::new(params.shifts[0], Rounding::HalfUp) else {
        return false;
    };
    let fits = |x: &[i8]| {
        // Inputs and fragment lengths are multiples of one aligned PIE vector.
        unsafe { nomi_pixel_energy(x.as_ptr(), 1, x.len() / 16) <= limit }
    };
    let mut valid = true;
    block.visit_strips(out, |strip, dest| {
        let step = strip.input_pixel_stride.max(c);
        for (x, dst) in strip
            .input
            .chunks(step)
            .zip(dest.chunks_mut(strip.output_pixel_stride))
        {
            let x = &x[..c];
            let dst = &mut dst[..16];
            if fits(x) {
                // The complete pixel and its 16 weights per channel are aligned.
                unsafe {
                    nomi_dense16(
                        &params,
                        x.as_ptr(),
                        strip.weights.as_ptr(),
                        dst.as_mut_ptr(),
                    )
                };
                if let Some(table) = block.channels.lut.filter(|_| params.needs_software_lut()) {
                    for v in dst {
                        *v = table.apply(*v);
                    }
                }
                continue;
            }
            // Each group starts at zero. The full filter's signed weight norm
            // also bounds every subset. A single tile always fits (16 * 128²).
            let mut tiles = (c / 16).div_ceil(2).min(4095);
            while tiles > 1 && !x.chunks(tiles * 16).all(fits) {
                tiles = tiles.div_ceil(2);
            }
            let mut sums = *block.channels.bias;
            valid &= Pie.accumulate_bounded(&mut sums, x, strip.weights, tiles);
            for (d, sum) in dst.iter_mut().zip(sums) {
                let v = scale.apply(sum);
                *d = block.channels.lut.map_or(v, |table| table.apply(v));
            }
        }
    }) && valid
}

/// Cauchy-Schwarz bounds the absolute value of every prefix, including border
/// windows with taps omitted. This certificate is useful for sparse activations
/// whose largest values occur in different pixels and channels.
fn energy_bias(block: &ConvBlock<'_>, input: &[i8]) -> Option<[u32; 16]> {
    let [kh, kw, channels] = block.filter_geometry();
    let weights = block.channels.weights;
    let pointwise = kh == 1 && kw == 1 && block.energy_limit.is_some();
    if block.is_depthwise()
        || (!pointwise && kw != 3)
        || input.is_empty()
        || !channels.is_multiple_of(16)
    {
        return None;
    }
    let (bias, packed) = initial_bias(&block.channels)?;
    let input_sq = *block.energy_cache.get_or_init(|| {
        // Scan complete aligned pixels. For a 3x3 filter, a clipped row is
        // contained in a three-pixel window; crossing rows only raises the bound.
        let scan = if pointwise {
            nomi_pixel_energy
        } else {
            nomi_three_pixel_energy
        };
        let row = unsafe { scan(input.as_ptr(), input.len() / channels, channels / 16) };
        row.saturating_mul(kh as u32)
    });
    if let Some(limit) = block.energy_limit {
        if input_sq > limit {
            return None;
        }
        if pointwise && input_sq > limit / 2 {
            // The compiler used the larger of the positive and negative weight
            // norms squared. A mixed-sign input needs at most twice that bound.
            let bounds = lane_bounds(block.range_cache, &[input]);
            if bounds.low.iter().any(|&v| v < 0) && bounds.high.iter().any(|&v| v > 0) {
                return None;
            }
        }
        return Some(packed);
    }
    within_energy_budget(weights, bias, input_sq).then_some(packed)
}

// The sources have already passed joined_segments. A repeated coarse pixel
// contributes exactly once to each output. Adding the independent maxima
// covers every concatenation, even when the maxima occur at different pixels.
#[inline(never)]
pub(super) fn joined_energy_bias(block: &JoinedBlock<'_>) -> Option<[u32; 16]> {
    let (bias, packed) = initial_bias(&block.channels)?;
    let mut input_sq = 0u32;
    for (&src, &channels) in block.sources.iter().zip(block.input_channels) {
        if src.is_empty() {
            return None;
        }
        // All source pixels are complete, aligned groups of 16 channels.
        let maximum =
            unsafe { nomi_pixel_energy(src.as_ptr(), src.len() / channels, channels / 16) };
        input_sq = input_sq.checked_add(maximum)?;
    }
    within_energy_budget(block.channels.weights, bias, input_sq).then_some(packed)
}

fn within_energy_budget(weights: &[i8], bias: [i32; 16], input_sq: u32) -> bool {
    // scales() bounds taps * 128² by i32::MAX.
    let mut sums = [0i32; 16];
    for chunk in weights.chunks(31 * 16) {
        let mut raw = MaybeUninit::<Packed>::uninit();
        // The largest partial is 31 * 128^2, within a signed 20-bit lane.
        unsafe { nomi_weight_squares(chunk.as_ptr(), chunk.len() / 16, raw.as_mut_ptr()) };
        let raw = unsafe { raw.assume_init_ref() };
        raw.add_to(&mut sums);
    }
    for (squared, b) in sums.into_iter().zip(bias) {
        let budget = 524287 - b.unsigned_abs();
        if u64::from(input_sq) * squared as u64 > u64::from(budget) * u64::from(budget) {
            return false;
        }
    }
    true
}
