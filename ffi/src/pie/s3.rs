use core::mem::MaybeUninit;
use nomi::qgraph::{ChannelBlock, LaneBounds, RangeCache, rounded_bias};
use nomi::quant::Rounding;

// Each half of QACC is 160 bits. The uninitialized bytes between halves
// are alignment padding, never read as integer values.
#[repr(C, align(16))]
struct Half([u32; 5]);
#[repr(C)]
struct Packed([Half; 2]);
const _: () = assert!(core::mem::size_of::<Packed>() == 64);

impl Packed {
    #[inline]
    fn lane(&self, lane: usize) -> i32 {
        let words = &self.0[lane / 8].0;
        let bit = lane % 8 * 20;
        let offset = bit % 32;
        let mut v = words[bit / 32] >> offset;
        if offset > 12 {
            v |= words[bit / 32 + 1] << (32 - offset);
        }
        ((v << 12) as i32) >> 12
    }
}

unsafe extern "C" {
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
            for j in 0..16 {
                result.positive[j] += positive.lane(j);
                result.negative[j] += negative.lane(j);
            }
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

pub(super) fn projection_bias(
    block: &ChannelBlock<'_>,
    measured: Option<(&RangeCache, &[&[i8]])>,
) -> Option<[u32; 16]> {
    let (initial, packed) = initial_bias(block)?;
    let sums = WeightSums::collect(block.weights, 16);
    if sums.fits(&initial, -128, 127) {
        return Some(packed);
    }
    let (cache, sources) = measured?;
    let bounds = cache.get_or_init(|| {
        let mut extrema = LaneBounds::default();
        for &source in sources {
            // Native dense projections accept aligned, whole 16-channel pixels.
            unsafe {
                nomi_range_i8(&mut extrema, source.as_ptr(), source.len() / 16);
            }
        }
        extrema
    });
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
    fn nomi_three_pixel_energy(x: *const i8, pixels: usize, vectors: usize) -> u32;
    fn nomi_weight_squares(w: *const i8, taps: usize, output: *mut Packed);
}

/// Cauchy-Schwarz bounds the absolute value of every prefix, including border
/// windows with taps omitted. This certificate is useful for sparse activations
/// whose largest values occur in different pixels and channels.
pub(super) fn energy_bias(block: &nomi::qgraph::ConvBlock<'_>, input: &[i8]) -> Option<[u32; 16]> {
    let [kh, kw, channels] = block.filter_geometry();
    let weights = block.channels.weights;
    if block.is_depthwise() || kw != 3 || input.is_empty() {
        return None;
    }
    let (bias, packed) = initial_bias(&block.channels)?;
    let input_sq = *block.energy_cache.get_or_init(|| {
        // Aligned full pixels. Each clipped filter row is contained in a run
        // of three pixels. Including runs across rows can only raise the bound.
        let row = unsafe {
            nomi_three_pixel_energy(input.as_ptr(), input.len() / channels, channels / 16)
        };
        row.saturating_mul(kh as u32)
    });
    if let Some(limit) = block.energy_limit {
        return (input_sq <= limit).then_some(packed);
    }
    let mut sums = [0u32; 16];
    for chunk in weights.chunks(31 * 16) {
        let mut raw = MaybeUninit::<Packed>::uninit();
        // The largest partial is 31 * 128^2, within a signed 20-bit lane.
        unsafe { nomi_weight_squares(chunk.as_ptr(), chunk.len() / 16, raw.as_mut_ptr()) };
        let raw = unsafe { raw.assume_init_ref() };
        for (lane, sum) in sums.iter_mut().enumerate() {
            *sum += raw.lane(lane) as u32;
        }
    }
    for (squared, b) in sums.into_iter().zip(bias) {
        let budget = 524287 - b.unsigned_abs();
        if u64::from(input_sq) * u64::from(squared) > u64::from(budget) * u64::from(budget) {
            return None;
        }
    }
    Some(packed)
}
