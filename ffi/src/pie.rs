//! ESP-IDF supplies the chip's short PIE multiply-accumulate entry point.
use nomi::qgraph::{BlockKernel, Lookup};
#[cfg(target_arch = "riscv32")]
mod binary;
mod depth;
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
    rows: usize,
    row_bytes: usize,
    lanes: usize,
}

const _: () = {
    assert!(core::mem::offset_of!(SmallStrip, rows) == 24);
    assert!(core::mem::offset_of!(SmallStrip, row_bytes) == 28);
    assert!(core::mem::offset_of!(SmallStrip, lanes) == 32);
};

#[cfg(target_arch = "riscv32")]
#[repr(C, align(16))]
struct Aligned([u32; 16]);

#[repr(C, align(16))]
struct Scale {
    bias: [u32; 16],
    shift: [i8; 16],
    blocks: usize,
    rows: usize,
    // -1 for plain multiplication, otherwise the number of positive doublings.
    doubles: i32,
}
const _: () = assert!(core::mem::offset_of!(Scale, doubles) == 88);

unsafe extern "C" {
    #[cfg(target_arch = "riscv32")]
    fn nomi_lookup_i16(
        pairs: *const u8,
        input: *const u8,
        out: *mut i8,
        blocks: usize,
        base: *const u16,
    );
    #[cfg(target_arch = "xtensa")]
    fn nomi_lookup_i16(table: *const u8, input: *const u8, out: *mut i8, samples: usize);
    fn nomi_lut16(bank: *const u8, input: *const i8, out: *mut i8, blocks: usize, column: u32);
    fn nomi_sum16(sums: *mut u32, input: *const i8, stride: usize, pixels: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_sum8_s16(sums: *mut i64, input: *const u8, stride: usize, pixels: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_centered_squares(
        sums: *mut i32,
        input: *const i8,
        stride: usize,
        frames: usize,
        centers: *const u8,
        shift: u32,
    );
    fn nomi_interleave(
        left: *const u8,
        right: *const u8,
        out: *mut i8,
        rows: usize,
        pairs: usize,
        stride: usize,
    );
    fn nomi_copy_rows(
        input: *const i8,
        out: *mut i8,
        rows: usize,
        vectors: usize,
        input_stride: usize,
        output_stride: usize,
    );
    fn nomi_add_i8(left: *const i8, right: *const i8, out: *mut i8, blocks: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_add_i8_shifted(left: *const i8, right: *const i8, out: *mut i8, blocks: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_add_i16_shifted(left: *const u8, right: *const u8, out: *mut u8, blocks: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_sub_i16_shifted(left: *const u8, right: *const u8, out: *mut u8, blocks: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_add_i16(left: *const u8, right: *const u8, out: *mut u8, blocks: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_sub_i16(left: *const u8, right: *const u8, out: *mut u8, blocks: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_mul_i16(left: *const u8, right: *const u8, out: *mut u8, blocks: usize, shift: u32);
    #[cfg(all(target_arch = "xtensa", feature = "espdl-transformer"))]
    fn nomi_bilinear_q6(out: *mut i8, blocks: usize, taps: u32, inputs: *const *const i8);
    #[cfg(feature = "espdl-transformer")]
    fn nomi_bilinear_q8(out: *mut i8, blocks: usize, taps: u32, inputs: *const *const i8);
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_mix_one(out: *mut i8, blocks: usize, taps: u32, shift: u32, x: *const i8);
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_mix_four(
        out: *mut i8,
        blocks: usize,
        taps: u32,
        shift: u32,
        a: *const i8,
        b: *const i8,
        c: *const i8,
        d: *const i8,
    );
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_clip_i16(input: *const u8, out: *mut u8, blocks: usize, bounds: *const i16);
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_rotary_row(
        x: *const i8,
        y: *const i8,
        real: *mut i8,
        imag: *mut i8,
        cos: *const u8,
        sin: *const u8,
        shift: u32,
        blocks: usize,
    );
    fn nomi_widen_i8(input: *const u8, out: *mut i8, blocks: usize, factor: u32);
    fn nomi_narrow_i16(input: *const u8, out: *mut i8, blocks: usize, shift: u32);
    #[cfg(target_arch = "riscv32")]
    fn nomi_shift_i16(input: *const u8, out: *mut i8, blocks: usize, shift: u32);
    #[cfg(target_arch = "riscv32")]
    fn nomi_left_i16(input: *const u8, out: *mut i8, blocks: usize, factor: u32);
    fn nomi_scale_i8(params: &Scale, x: *const i8, factors: *const i8, out: *mut i8);
    fn nomi_max_i8(left: *const i8, right: *const i8, out: *mut i8, blocks: usize);
    fn nomi_pool2_16(x: *const i8, out: *mut i8, pitch: usize, channels: usize, pixels: usize);
    fn nomi_pool2_8(x: *const i8, out: *mut i8, pitch: usize, channels: usize, pixels: usize);
    fn nomi_pool3_16(x: *const i8, out: *mut i8, pitch: usize, channels: usize, pixels: usize);
    fn nomi_pool3_8(x: *const i8, out: *mut i8, pitch: usize, channels: usize, pixels: usize);
    fn nomi_quarters(x: *const i8, out: *mut i8, pitch: usize, pixel: usize, pixels: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_thirds(x: *const i8, out: *mut i8, pitch: usize, pixel: usize, pixels: usize);
    #[cfg(target_arch = "riscv32")]
    fn nomi_thirds16(x: *const i8, out: *mut i8, pitch: usize, pixel: usize, pixels: usize);
    fn nomi_softmax_peak(x: *const i8, blocks: usize) -> i32;
    fn nomi_softmax_sum(x: *const i8, table: *const f32, width: usize, peak: i32) -> u32;
    fn nomi_softmax_write(
        x: *const i8,
        table: *const f32,
        out: *mut i8,
        width: usize,
        peak: i32,
        factors: *const f32,
    );
    fn nomi_rgb_strip16(param: &Projection, strip: &SmallStrip, w: *const i8);
    #[cfg(target_arch = "xtensa")]
    fn nomi_rgb_partial(param: &Projection, strip: &SmallStrip, w: *const i8);
    #[cfg(target_arch = "xtensa")]
    fn nomi_gray_strip(param: &Projection, strip: &SmallStrip, w: *const i8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_gray_strip8(param: &Projection, strip: &SmallStrip, w: *const i8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_gray_strip16(param: &Projection, strip: &SmallStrip, w: *const i8);
    fn nomi_unaligned_strip(param: &Projection, strip: &SmallStrip, w: *const i8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_rgb_strip8(param: &Projection, strip: &SmallStrip, w: *const i8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_rgb_strip16_split(param: &Projection, strip: &SmallStrip, w: *const i8);
    fn nomi_8in_strip16(param: &Projection, strip: &SmallStrip, w: *const i8);
    fn nomi_16in_strip8(param: &Projection, strip: &SmallStrip, w: *const i8);
    fn nomi_8in_2x2_strip16(param: &Projection, strip: &SmallStrip, w: *const i8);
    fn nomi_16in_2x2_strip8(param: &Projection, strip: &SmallStrip, w: *const i8);
    fn nomi_dense16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_join16(param: &Projection, inputs: *mut Segment, weights: *const i8, out: *mut i8);
    fn nomi_prefix16(param: &Projection, x: *const i8, w: *const i8, partial: *mut u32);
    fn nomi_point8in_strip16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_point8in_partial16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_point8in_partial8(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_point_partial16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_point_pairs16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_point_strip16(
        param: &Projection,
        x: *const i8,
        w: *const i8,
        out: *mut i8,
        pixels: usize,
    );
    fn nomi_strip16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_single_2x2(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_depth3_s16(
        param: &Projection,
        x: *const i8,
        w: *const i8,
        out: *mut i8,
        pixels: usize,
        row_steps: *const usize,
    );
    #[cfg(target_arch = "riscv32")]
    fn nomi_depth2_s16(
        param: &Projection,
        x: *const i8,
        w: *const i8,
        out: *mut i8,
        pixels: usize,
        row_steps: *const usize,
    );
    fn nomi_depth3_strip16(
        param: &Projection,
        x: *const i8,
        w: *const i8,
        out: *mut i8,
        pixels: usize,
        row_steps: *const usize,
    );
    fn nomi_depth3_partial16(
        param: &Projection,
        x: *const i8,
        w: *const i8,
        out: *mut i8,
        pixels: usize,
        row_steps: *const usize,
    );
    fn nomi_depth3_partial8(
        param: &Projection,
        x: *const i8,
        w: *const i8,
        out: *mut i8,
        pixels: usize,
        row_steps: *const usize,
    );
    fn nomi_depth_s16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_depth_rows16(
        param: &Projection,
        x: *const i8,
        w: *const i8,
        out: *mut i8,
        pixels: usize,
    );
    fn nomi_depth_strip16(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_depth_strip16_unaligned(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    fn nomi_depth_strip8(param: &Projection, x: *const i8, w: *const i8, out: *mut i8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_requant16(sums: *const i32, shifts: *const i8, out: *mut i8);
    fn nomi_point_s16(params: &[u32; 8], x: *const u8, w: *const u8, out: *mut u8);
    fn nomi_project_s16(params: &Projection, x: *const u8, weights: *const u8, out: *mut u8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_layer_s8_pairs(
        bias: *const i32,
        x: *const i8,
        w: *const i8,
        y: *mut i8,
        shifts: *const i8,
        shape: &[u32; 5],
    );
    #[cfg(target_arch = "riscv32")]
    fn nomi_layer_s16(
        bias: *const u8,
        x: *const u8,
        w: *const u8,
        y: *mut u8,
        shifts: *const u8,
        shape: &[u32; 5],
    );
    #[cfg(target_arch = "riscv32")]
    fn nomi_layer_s16_words(
        bias: *const u8,
        x: *const u8,
        w: *const u8,
        y: *mut u8,
        shifts: *const u8,
        shape: &[u32; 5],
    );
    #[cfg(target_arch = "riscv32")]
    fn nomi_project_s16_w8(params: &Projection, x: *const u8, weights: *const u8, out: *mut u8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_project_s16_words(params: &Projection, x: *const u8, weights: *const u8, out: *mut u8);
    #[cfg(target_arch = "riscv32")]
    fn nomi_project_s16_w8_words(
        params: &Projection,
        x: *const u8,
        weights: *const u8,
        out: *mut u8,
    );
    #[cfg(target_arch = "riscv32")]
    fn nomi_project_rows_s16(params: &Projection, x: *const u8, weights: *const u8, out: *mut u8);
    fn nomi_dot_s16(x: *const u8, w: *const u8, tiles: usize) -> i64;
    #[cfg(target_arch = "riscv32")]
    fn nomi_dot_s16_s8(x: *const u8, w: *const u8, tiles: usize) -> i64;
    #[cfg(feature = "espdl-transformer")]
    fn nomi_moments_s8(x: *const i8, tiles: usize, sum: *mut i32) -> i64;
    #[cfg(feature = "espdl-transformer")]
    fn nomi_moments_s16(x: *const i8, tiles: usize, sum: *mut i32) -> i64;
    #[cfg(all(
        feature = "espdl-transformer",
        any(target_arch = "xtensa", feature = "esp32p4-fp")
    ))]
    fn nomi_norm_s8(
        x: *const i8,
        gain: *const u8,
        bias: *const u8,
        out: *mut i8,
        params: &[f32; 4],
        blocks: usize,
    );
    #[cfg(all(
        feature = "espdl-transformer",
        any(target_arch = "xtensa", feature = "esp32p4-fp")
    ))]
    fn nomi_norm_s16(
        x: *const i8,
        gain: *const u8,
        bias: *const u8,
        out: *mut i8,
        params: &[f32; 4],
        blocks: usize,
    );
    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn nomi_norm_scaled_s8(
        x: *const i8,
        pairs: *const [f32; 2],
        out: *mut i8,
        stats: &[f32; 2],
        blocks: usize,
    );
    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn nomi_norm_scaled_s16(
        x: *const i8,
        pairs: *const [f32; 2],
        out: *mut i8,
        stats: &[f32; 2],
        blocks: usize,
    );
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_dots_64(query: *const i8, keys: *const i8, dots: *mut i32, count: usize);
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_dots_24(query: *const i8, keys: *const i8, dots: *mut i32, count: usize);
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_dots_24_s16(query: *const i8, keys: *const i8, dots: *mut i32, count: usize);
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_key_upper(q: *const i8, bounds: *const i8) -> i32;
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_key_bounds(keys: *const i8, bounds: *mut i8, panels: usize);
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_attention_project64(
        x: *const i8,
        weights: *const i8,
        sums: *mut i32,
        gap: usize,
        add: u32,
    );
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_attention_add_one(factor: i32, weights: *const i8, sums: *mut i32, stride: usize);
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_byte_scores(
        previous: i32,
        dots: *const i32,
        table: *const u32,
        factors: *mut i8,
        tiles: usize,
        shift: u32,
        zero_distance: u32,
    ) -> u64;
    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn nomi_attention_rescale(acc: *mut i32, bits: u32, blocks: usize);
    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn nomi_scores_24_s16(
        query: *const i8,
        keys: *const i8,
        scores: *mut i32,
        count: usize,
        scale: u32,
        peak: u32,
    ) -> u32;
    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn nomi_attention_logits(dots: *mut i32, scale: u32, peak: u32, blocks: usize) -> u32;
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_weighted_sum_24(acc: *mut i32, factors: *const i8, values: *const i8, tiles: usize);
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_weighted_sum(
        acc: *mut i32,
        factors: *const i8,
        values: *const i8,
        width: usize,
        tiles: usize,
    );
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_split_weights(factors: *const u32, low: *mut i16, high: *mut i16, rows: usize) -> u32;
    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn nomi_weighted_sum_s16(
        totals: *mut i64,
        high: *const i16,
        values: *const i8,
        stride: usize,
        rows: usize,
        low: *const i16,
    );
    fn nomi_dot_s8(x: *const u8, w: *const u8, tiles: usize) -> i32;
    fn nomi_mac16(scratch: *mut u32, x: *const i8, w: *const i8, tiles: usize);
}

// A pitch such as 100 changes the leading fragment on every row.
// Reduce only complete aligned vectors, without reading adjacent rows.
#[inline(never)]
fn partial_peak(row: &[i8]) -> i32 {
    let start = row.as_ptr().align_offset(16);
    let blocks = row.len().saturating_sub(start) / 16;
    if blocks < 2 {
        return i32::from(*row.iter().max().unwrap());
    }
    let peak = unsafe { nomi_softmax_peak(row[start..].as_ptr(), blocks) };
    row[..start]
        .iter()
        .chain(&row[start + blocks * 16..])
        .fold(peak, |m, &v| m.max(i32::from(v)))
}

// Both chips can gather unsigned indices from aligned four-column
// banks. Legacy S3 packs use signed-order byte tables (column tag 5).
fn native_lookup(table: Lookup<'_>) -> Option<(*const u8, u32)> {
    #[cfg(target_arch = "xtensa")]
    if let Some(bytes) = table.compact() {
        return Some((bytes.as_ptr(), 5));
    }
    table
        .word_bank()
        .filter(|(bank, _)| bank.as_ptr() as usize & 15 == 0)
        .map(|(bank, column)| (bank.as_ptr(), u32::from(column)))
}

#[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
#[inline(never)]
fn weighted_sums16(
    totals: &mut [i64],
    factors: &[u32],
    values: &[i8],
    block_bytes: Option<usize>,
) -> bool {
    use core::mem::MaybeUninit;

    #[repr(align(16))]
    struct Buffer<T>(T);
    if !(8..=64).contains(&factors.len())
        || !factors.len().is_multiple_of(4)
        || !(8..=64).contains(&totals.len())
        || !totals.len().is_multiple_of(8)
        || (totals.as_ptr() as usize | values.as_ptr() as usize | factors.as_ptr() as usize) & 15
            != 0
    {
        return false;
    }
    let (pitch, step) = if let Some(step) = block_bytes {
        // Only the suffix of the final block must be present. Check the
        // extent with division before using the caller-supplied stride.
        let needed = factors.len() * 16;
        if step < needed
            || !step.is_multiple_of(16)
            || values.len() < needed
            || (values.len() - needed) / step < totals.len() / 8 - 1
        {
            return false;
        }
        (16, step)
    } else {
        let pitch = totals.len() * 2;
        if pitch * factors.len() != values.len() {
            return false;
        }
        (pitch, 16)
    };
    // For a negative low halfword, add one to the upper halfword:
    // w = low + high * 65536. For w < 2^30 the adjusted high fits i16.
    // Even 64 products of magnitude 2^30 fit in each sum.
    let mut low = Buffer(MaybeUninit::<[i16; 64]>::uninit());
    let mut high = Buffer(MaybeUninit::<[i16; 64]>::uninit());
    // Split eight rows at a time, padding a final group of four inside
    // the scratch buffers only. Reject out-of-range coefficients before
    // touching totals. This initializes every 16-byte vector the two
    // projections will read. Unused vectors are never exposed as i16.
    let used = unsafe {
        nomi_split_weights(
            factors.as_ptr(),
            low.0.as_mut_ptr().cast(),
            high.0.as_mut_ptr().cast(),
            factors.len(),
        )
    };
    if used >= 1 << 30 {
        return false;
    }
    for (i, group) in totals.chunks_exact_mut(8).enumerate() {
        let x = values[i * step..].as_ptr();
        // Both passes stay inside the final full row. The high sums are
        // shifted in place in this aligned group of eight before adding
        // the low products. Even 64 * 2^30 * 2^15 fits in each i64.
        unsafe {
            nomi_weighted_sum_s16(
                group.as_mut_ptr(),
                high.0.as_ptr().cast(),
                x,
                pitch,
                factors.len(),
                low.0.as_ptr().cast(),
            );
        }
    }
    true
}

#[cfg(all(
    target_arch = "riscv32",
    feature = "espdl-transformer",
    feature = "esp32p4-fp"
))]
impl Pie {
    // Each contiguous 64-byte query and each 64-word accumulator keeps
    // its base alignment. K has four 64x16 blocks per panel. Each of the
    // four V strips must span the same number of complete panels.
    #[inline(always)]
    fn panel_strip(keys: &[[i8; 4096]], values: &[i8], shift: u8, buffers: usize) -> Option<usize> {
        let strip = values.len() / 4;
        let addresses = buffers | keys.as_ptr().addr() | values.as_ptr().addr();
        (!keys.is_empty()
            && shift <= 21
            && keys.len() <= strip / 1024
            && (addresses | strip) & 15 == 0)
            .then_some(strip)
    }

    #[inline(always)]
    unsafe fn group_panels<const BOUNDED: bool>(
        &self,
        group: &mut nomi::qgraph::attention::ByteGroup<'_>,
        strip: usize,
    ) {
        let mut values = group.values.as_ptr();
        let mut skipped = 0;
        for (i, k) in group.keys.iter().enumerate() {
            let bounds = group.bounds.get(i.wrapping_sub(1));
            group.for_each(|row| {
                if BOUNDED && let Some(b) = bounds {
                    // q+·max(K) + q-·min(K) bounds every signed dot.
                    // No new peak and a gap beyond the last nonzero LUT
                    // entry imply a zero subtotal and a zero V contribution.
                    let before = row.peak();
                    let bound = unsafe { nomi_key_upper(row.query.as_ptr(), b.as_ptr()) };
                    if row.excludes(bound) {
                        row.advance(self, before, 0);
                        skipped += 1;
                        return;
                    }
                }
                // Each query and sum row advances by a multiple of 16.
                unsafe {
                    self.attention_panel(row, k, values, strip);
                }
            });
            // Each full panel covers 1,024 bytes in every value strip.
            values = unsafe { values.add(1024) };
        }
        group.skipped = skipped;
    }
    // The caller validates PIE alignment, shift and full value strips.
    #[inline(always)]
    unsafe fn attention_panel(
        &self,
        panels: &mut nomi::qgraph::attention::BytePanels<'_>,
        k: &[i8; 4096],
        values: *const i8,
        strip: usize,
    ) {
        // The query, each key panel, both scratch buffers and the
        // score table have fixed extents. All PIE loads are aligned.
        let pair = unsafe {
            nomi_attention_project64(
                panels.query.as_ptr(),
                k.as_ptr(),
                panels.dots.as_mut_ptr(),
                0,
                0,
            );
            nomi_byte_scores(
                panels.peak(),
                panels.dots.as_ptr(),
                panels.scores.as_ptr(),
                panels.factors.as_mut_ptr(),
                4,
                panels.shift.into(),
                panels.zero_distance,
            )
        };
        let subtotal = (pair >> 32) as u32;
        panels.advance(self, pair as i32, subtotal);
        if subtotal != 0 {
            // Every strip contains at least 1024 bytes per full panel.
            unsafe {
                nomi_attention_project64(
                    panels.factors.as_ptr(),
                    values,
                    panels.acc.as_mut_ptr(),
                    strip - 1024,
                    1,
                );
            }
        }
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
    fn lookup_in_place(&self, table: Lookup<'_>, values: &mut [i8]) -> bool {
        let Some((bank, column)) = native_lookup(table) else {
            return false;
        };
        let p = values.as_mut_ptr();
        if values.is_empty() || (p.addr() | values.len()) & 15 != 0 {
            return false;
        }
        // Both PIE loops read each full vector before overwriting it.
        unsafe { nomi_lut16(bank, p, p, values.len() / 16, column) };
        true
    }
    fn prefer_band_lookup(&self, table: Lookup<'_>, values: &[i8]) -> bool {
        // Amortize a second pass over at least eight vectors. Keep ReLU
        // and legacy byte tables in the existing per-block path.
        values.len() >= 128
            && (values.as_ptr().addr() | values.len()) & 15 == 0
            && table.word_bank().is_some()
            && native_lookup(table).is_some()
    }
    fn lookup16(
        &self,
        bank: &[u8],
        table: nomi::graph::Span,
        input: &[u8],
        out: &mut [i8],
        round: nomi::quant::Rounding,
    ) -> bool {
        if table.len != 4098 || input.len() != out.len() || out.is_empty() {
            return false;
        }
        let Ok(entries) = table.read(bank) else {
            return false;
        };
        let addr = entries.as_ptr() as usize;
        let alignment = input.as_ptr() as usize | out.as_ptr() as usize | input.len();
        if (addr | alignment) & 1 != 0 {
            return false;
        }
        #[cfg(target_arch = "riscv32")]
        {
            if round != nomi::quant::Rounding::HalfEven || alignment & 15 != 0 {
                return false;
            }
            // A word gather reads two entries. A table beginning in a high
            // halfword needs two valid bytes before it, a low one needs two
            // after it. Fall back at bank boundaries, even for the last index.
            let skew = addr & 2;
            let Some(start) = (table.start as usize).checked_sub(skew) else {
                return false;
            };
            let Some(pairs) = bank[start..].get(..4100) else {
                return false;
            };
            #[repr(align(16))]
            struct Base([u16; 8]);
            let base = Base([1024 + (skew / 2) as u16; 8]);
            unsafe {
                nomi_lookup_i16(
                    pairs.as_ptr(),
                    input.as_ptr(),
                    out.as_mut_ptr(),
                    out.len() / 16,
                    base.0.as_ptr(),
                )
            }
        }
        #[cfg(target_arch = "xtensa")]
        {
            if round != nomi::quant::Rounding::HalfUp {
                return false;
            }
            // Index relative to the middle entry ranges from -1024 to +1024.
            unsafe {
                nomi_lookup_i16(
                    entries.as_ptr(),
                    input.as_ptr(),
                    out.as_mut_ptr(),
                    out.len() / 2,
                )
            }
        }
        true
    }
    fn interleave(&self, left: &[u8], right: &[u8], out: &mut [i8], layout: [usize; 3]) -> bool {
        let [stride, start, pairs] = layout;
        if pairs < 16
            || !pairs.is_multiple_of(8)
            || pairs > usize::MAX / 2
            || start.checked_add(pairs).is_none_or(|end| end > stride)
            || (left.as_ptr().addr() | right.as_ptr().addr() | out.as_ptr().addr() | stride) & 15
                != 0
            || (!pairs.is_multiple_of(16) && start % 16 > 8)
            || out.is_empty()
            || !out.len().is_multiple_of(2 * pairs)
        {
            return false;
        }
        let rows = out.len() / (2 * pairs);
        if rows.checked_mul(stride) != Some(left.len()) || left.len() != right.len() {
            return false;
        }
        // Each unaligned 16-byte interval lies in two complete, aligned
        // vectors of the same row. A final half vector fits in just one.
        unsafe {
            nomi_interleave(
                left.as_ptr().add(start),
                right.as_ptr().add(start),
                out.as_mut_ptr(),
                rows,
                pairs,
                stride,
            );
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
            || width > 256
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
    fn add_bias_in_place(
        &self,
        row: &mut [i8],
        bias: &[i8],
        wide: bool,
    ) -> Option<core::ops::Range<usize>> {
        if row.len() != bias.len() || row.len() < 16 {
            return None;
        }
        let (x, y) = (row.as_mut_ptr(), bias.as_ptr());
        // Both PIE loops consume the entire left vector before its store.
        // Only the right operand needs a second load for a shifted row.
        #[cfg(target_arch = "xtensa")]
        {
            if wide || (x as usize | y as usize) & 15 != 0 {
                return None;
            }
            let blocks = row.len() / 16;
            unsafe { nomi_add_i8(x, y, x, blocks) };
            Some(0..blocks * 16)
        }
        #[cfg(target_arch = "riscv32")]
        {
            let (start, blocks, shifted) =
                binary::interior(x as usize, y as usize, x as usize, row.len())?;
            if wide && start % 2 != 0 {
                return None;
            }
            unsafe {
                let x = x.add(start);
                let y = y.add(start);
                match (wide, shifted) {
                    (false, false) => nomi_add_i8(x, y, x, blocks),
                    (false, true) => nomi_add_i8_shifted(x, y, x, blocks),
                    (true, false) => nomi_add_i16(x.cast(), y.cast(), x.cast(), blocks),
                    (true, true) => nomi_add_i16_shifted(x.cast(), y.cast(), x.cast(), blocks),
                }
            }
            Some(start..start + blocks * 16)
        }
    }
    fn add(&self, a: &[i8], b: &[i8], out: &mut [i8]) -> bool {
        if a.len() != out.len() || b.len() != out.len() || out.len() < 16 {
            return false;
        }
        let (x, y, z) = (
            a.as_ptr() as usize,
            b.as_ptr() as usize,
            out.as_ptr() as usize,
        );
        #[cfg(target_arch = "xtensa")]
        let (start, blocks, op) = {
            if (x | y | z) & 15 != 0 {
                return false;
            }
            (0, out.len() / 16, nomi_add_i8)
        };
        #[cfg(target_arch = "riscv32")]
        let (start, blocks, op) = {
            let Some((start, blocks, shifted)) = binary::interior(x, y, z, out.len()) else {
                return false;
            };
            (
                start,
                blocks,
                if shifted {
                    nomi_add_i8_shifted
                } else {
                    nomi_add_i8
                },
            )
        };
        let end = start + blocks * 16;
        // The aligned stores and both source vectors stay within each row.
        unsafe {
            op(
                a.as_ptr().add(start),
                b.as_ptr().add(start),
                out.as_mut_ptr().add(start),
                blocks,
            );
        }
        for i in (0..start).chain(end..out.len()) {
            out[i] = a[i].saturating_add(b[i]);
        }
        true
    }
    #[cfg(target_arch = "riscv32")]
    fn add_sub16(&self, a: &[u8], b: &[u8], out: &mut [u8], subtract: bool) -> usize {
        if out.len() < 16 || a.len() != out.len() || b.len() != out.len() {
            return 0;
        }
        let Some((start, blocks, shifted)) = binary::interior(
            a.as_ptr() as usize,
            b.as_ptr() as usize,
            out.as_ptr() as usize,
            out.len(),
        ) else {
            return 0;
        };
        if !start.is_multiple_of(2) {
            return 0;
        }
        let op = match (subtract, shifted) {
            (true, true) => nomi_sub_i16_shifted,
            (true, false) => nomi_sub_i16,
            (false, true) => nomi_add_i16_shifted,
            (false, false) => nomi_add_i16,
        };
        for i in (0..start).step_by(2) {
            let x = i16::from_le_bytes([a[i], a[i + 1]]);
            let y = i16::from_le_bytes([b[i], b[i + 1]]);
            let v = if subtract {
                x.saturating_sub(y)
            } else {
                x.saturating_add(y)
            };
            out[i..i + 2].copy_from_slice(&v.to_le_bytes());
        }
        // The prefix and suffix cover the aligned reads around b. The
        // caller handles any remaining whole samples after the last vector.
        unsafe {
            op(
                a.as_ptr().add(start),
                b.as_ptr().add(start),
                out.as_mut_ptr().add(start),
                blocks,
            )
        };
        start + blocks * 16
    }
    #[cfg(target_arch = "riscv32")]
    fn mul16(&self, a: &[u8], b: &[u8], out: &mut [u8], shift: u8) -> bool {
        if out.is_empty()
            || a.len() != out.len()
            || b.len() != out.len()
            || !(1..=31).contains(&shift)
            || (a.as_ptr() as usize | b.as_ptr() as usize | out.as_ptr() as usize | out.len()) & 15
                != 0
        {
            return false;
        }
        // Each block reads two vectors (which may alias) and writes one.
        unsafe {
            nomi_mul_i16(
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                out.len() / 16,
                u32::from(shift),
            )
        };
        true
    }
    fn requantize_band(
        &self,
        input: &[u8],
        out: &mut [i8],
        widths: [usize; 2],
        shift: i8,
        round: nomi::quant::Rounding,
    ) -> bool {
        #[cfg(target_arch = "riscv32")]
        if round != nomi::quant::Rounding::HalfEven {
            return false;
        }
        #[cfg(target_arch = "xtensa")]
        if round != nomi::quant::Rounding::HalfUp
            || !matches!((widths, shift), ([1, 2], -8) | ([2, 1], 8))
        {
            return false;
        }
        if input.is_empty()
            || (input.as_ptr() as usize | out.as_ptr() as usize | input.len() | out.len()) & 15 != 0
        {
            return false;
        }
        // Each loop traverses whole vectors. Widening and narrowing consume
        // sixteen elements per iteration, a word-to-word shift consumes eight.
        let (op, arg, blocks) = match widths {
            [1, 2] if out.len() / 2 == input.len() && (-8..=0).contains(&shift) => (
                nomi_widen_i8 as unsafe extern "C" fn(*const u8, *mut i8, usize, u32),
                1 << -shift,
                input.len() / 16,
            ),
            [2, 1] if input.len() / 2 == out.len() && (1..=15).contains(&shift) => {
                (nomi_narrow_i16 as _, shift as u32, out.len() / 16)
            }
            #[cfg(target_arch = "riscv32")]
            [2, 2] if input.len() == out.len() && (1..=15).contains(&shift) => {
                (nomi_shift_i16 as _, shift as u32, input.len() / 16)
            }
            #[cfg(target_arch = "riscv32")]
            [2, 2] if input.len() == out.len() && (-14..=-1).contains(&shift) => {
                (nomi_left_i16 as _, 1 << -shift, input.len() / 16)
            }
            _ => return false,
        };
        unsafe { op(input.as_ptr(), out.as_mut_ptr(), blocks, arg) };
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
        // Even an all-(-128) input fits a signed 20-bit S3 lane through
        // 2^12 samples. Each signed 32-bit P4 lane holds 2^24 samples.
        let limit = if cfg!(target_arch = "xtensa") {
            1 << 12
        } else {
            1 << 24
        };
        if pixels > limit {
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

    #[cfg(target_arch = "riscv32")]
    fn sum_channels16(&self, input: &[u8], stride: usize, sums: &mut [i64; 8]) -> bool {
        if stride == 0
            || input.len() < 16
            || !(input.len() - 16).is_multiple_of(stride)
            || (stride | input.as_ptr() as usize | sums.as_ptr() as usize) & 15 != 0
        {
            return false;
        }
        let pixels = (input.len() - 16) / stride + 1;
        // The final vector ends at the slice boundary. All possible i16
        // sums on a 32-bit target fit in the eight signed 64-bit QACC lanes.
        unsafe { nomi_sum8_s16(sums.as_mut_ptr(), input.as_ptr(), stride, pixels) };
        true
    }

    #[cfg(target_arch = "riscv32")]
    fn sum_centered_squares(
        &self,
        input: &[i8],
        stride: usize,
        centers: &[u8],
        shift: u8,
        sums: &mut [i32; 16],
    ) -> bool {
        if stride == 0
            || input.len() < 16
            || !(input.len() - 16).is_multiple_of(stride)
            || centers.len() != 32
            || !(1..=31).contains(&shift)
            || (stride
                | input.as_ptr() as usize
                | centers.as_ptr() as usize
                | sums.as_ptr() as usize)
                & 15
                != 0
        {
            return false;
        }
        let frames = (input.len() - 16) / stride + 1;
        if frames > i32::MAX as usize / 32767 {
            return false;
        }
        // The final input load ends at the slice boundary. Rounded terms
        // are saturated to 0..=32767 before entering the word sums.
        unsafe {
            nomi_centered_squares(
                sums.as_mut_ptr(),
                input.as_ptr(),
                stride,
                frames,
                centers.as_ptr(),
                u32::from(shift),
            )
        };
        true
    }

    fn softmax(
        &self,
        src: &[i8],
        out: &mut [i8],
        width: usize,
        table: &[f32; 256],
        scale: f32,
        rounding: nomi::quant::Rounding,
    ) -> bool {
        #[cfg(target_arch = "xtensa")]
        let (mode, limit) = (nomi::quant::Rounding::HalfUp, 0.5);
        #[cfg(target_arch = "riscv32")]
        let (mode, limit) = (nomi::quant::Rounding::HalfEven, 127.);
        // The peak contributes 1. Thus every rescaled value is nonnegative
        // and the S3 conversion (including the half) fits a signed word.
        if width < 32
            || src.len() != out.len()
            || !src.len().is_multiple_of(width)
            || rounding != mode
            || !(0.0..=1_073_741_824.).contains(&scale)
            || table[0] != 1.
            || !table.iter().all(|x| (0.0..=1.).contains(x))
        {
            return false;
        }
        let aligned = (src.as_ptr() as usize | width) & 15 == 0;
        for (row, dest) in src.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
            let peak = if aligned {
                // Every row spans at least two complete aligned vectors.
                unsafe { nomi_softmax_peak(row.as_ptr(), width / 16) }
            } else {
                partial_peak(row)
            };
            // Both loops visit the same signed bytes. The distance to their
            // maximum indexes a complete 256-word table. Use the same Rust
            // division as the portable path, including on Xtensa.
            unsafe {
                let sum = nomi_softmax_sum(row.as_ptr(), table.as_ptr(), width, peak);
                let factors = [1. / f32::from_bits(sum), scale, limit];
                nomi_softmax_write(
                    row.as_ptr(),
                    table.as_ptr(),
                    dest.as_mut_ptr(),
                    width,
                    peak,
                    factors.as_ptr(),
                );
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

    fn max_pool_strip(
        &self,
        input: &[i8],
        out: &mut [i8],
        pitch: usize,
        channels: usize,
        kernel: usize,
    ) -> bool {
        let alignment = input.as_ptr() as usize | out.as_ptr() as usize | pitch | channels;
        if !matches!(kernel, 2 | 3)
            || alignment & 7 != 0
            || channels == 0
            || out.is_empty()
            || !out.len().is_multiple_of(channels)
        {
            return false;
        }
        // Consecutive output pixels advance by two input pixels. A 3x3
        // window reads one further pixel at the end of each row.
        let width = out
            .len()
            .saturating_mul(2)
            .saturating_add((kernel - 2) * channels);
        if width > pitch || pitch.saturating_mul(kernel - 1).saturating_add(width) != input.len() {
            return false;
        }
        let run = match (kernel, alignment & 15 == 0) {
            (2, true) => nomi_pool2_16,
            (2, false) => nomi_pool2_8,
            (_, true) => nomi_pool3_16,
            (_, false) => nomi_pool3_8,
        };
        // Each read is inside the checked window. Every channel iteration
        // writes one aligned vector or half-vector in this output row.
        unsafe {
            run(
                input.as_ptr(),
                out.as_mut_ptr(),
                pitch,
                channels,
                out.len() / channels,
            );
        }
        true
    }

    fn average_strip(&self, strip: nomi::qgraph::AverageStrip<'_>, out: &mut [i8]) -> bool {
        use nomi::{qgraph::AveragePair, quant::Rounding};
        let run = match (strip.kind, strip.rounding) {
            #[cfg(target_arch = "xtensa")]
            (AveragePair::Quarter, Rounding::HalfUp) => nomi_quarters,
            #[cfg(target_arch = "riscv32")]
            (AveragePair::Quarter, Rounding::HalfEven) => nomi_quarters,
            #[cfg(target_arch = "riscv32")]
            (AveragePair::Third, Rounding::HalfEven) => nomi_thirds,
            #[cfg(target_arch = "riscv32")]
            (AveragePair::Third16, Rounding::HalfEven) => nomi_thirds16,
            _ => return false,
        };
        let width = out.len().saturating_mul(2);
        let rows = strip.kind.rows();
        if (strip.input.as_ptr() as usize | out.as_ptr() as usize | strip.pitch | strip.pixel) & 15
            != 0
            || strip.pixel == 0
            || out.is_empty()
            || !out.len().is_multiple_of(strip.pixel)
            || width > strip.pitch
            || strip.pitch.saturating_mul(rows - 1).saturating_add(width) != strip.input.len()
        {
            return false;
        }
        // Each step consumes two complete pixel vectors from each of the
        // checked rows and writes one vector inside the disjoint output.
        unsafe {
            run(
                strip.input.as_ptr(),
                out.as_mut_ptr(),
                strip.pitch,
                strip.pixel,
                out.len() / strip.pixel,
            );
        }
        true
    }

    #[inline(never)]
    fn scale_channels(
        &self,
        input: &[i8],
        factors: &[i8],
        out: &mut [i8],
        shift: i8,
        positive: Option<i8>,
        rounding: nomi::quant::Rounding,
    ) -> bool {
        use nomi::quant::Rounding;
        if out.is_empty()
            || input.len() != out.len()
            || factors.is_empty()
            || !input.len().is_multiple_of(factors.len())
            || (input.as_ptr() as usize | out.as_ptr() as usize | factors.len()) & 15 != 0
            || positive.is_some_and(|s| !(-7..=0).contains(&s))
        {
            return false;
        }
        // A view can start inside another tensor at a byte offset. Realign
        // its short channel vector once when every pixel reuses the factors.
        #[repr(align(16))]
        struct Factors([i8; 256]);
        let mut scratch;
        let factors = if factors.as_ptr() as usize & 15 == 0 {
            factors
        } else if factors.len() < input.len() && factors.len() <= 256 {
            scratch = Factors([0; 256]);
            let row = &mut scratch.0[..factors.len()];
            row.copy_from_slice(factors);
            row
        } else {
            return false;
        };
        #[cfg(target_arch = "xtensa")]
        let bias = {
            // Largest rounded initial value plus one signed product fits QACC.
            if rounding != Rounding::HalfUp || !(0..=19).contains(&shift) {
                return false;
            }
            let Some((_, packed)) = nomi::qgraph::rounded_bias(&[0; 16], shift as u8) else {
                return false;
            };
            packed
        };
        #[cfg(target_arch = "riscv32")]
        let bias = {
            if rounding != Rounding::HalfEven || !(0..=31).contains(&shift) {
                return false;
            }
            [0; 16]
        };
        let params = Scale {
            bias,
            shift: [shift; 16],
            blocks: factors.len() / 16,
            rows: out.len() / factors.len(),
            doubles: positive.map_or(-1, |s| -i32::from(s)),
        };
        // Each row reads one complete copy of the factors. For PReLU the
        // positive and negative products have disjoint nonzero lanes.
        unsafe { nomi_scale_i8(&params, input.as_ptr(), factors.as_ptr(), out.as_mut_ptr()) };
        true
    }

    #[inline(never)]
    fn projection16(&self, b: &nomi::qgraph::wide::Projection16<'_>, out: &mut [u8]) -> bool {
        let Some(positions) = b.positions(out.len()) else {
            return false;
        };
        // The mixed-width loop consumes four halfwords and four sets of
        // eight signed bytes. Only the input may be aligned to eight.
        let unit = if b.weight8 { 8 } else { 16 };
        #[cfg(target_arch = "xtensa")]
        if b.rounding != nomi::quant::Rounding::HalfUp
            || b.weight8
            || b.shifts.iter().any(|&s| s != b.shifts[0])
        {
            return false;
        }
        #[cfg(target_arch = "riscv32")]
        if b.rounding != nomi::quant::Rounding::HalfEven {
            return false;
        }
        let output = out.as_ptr() as usize | b.output_stride;
        let words = cfg!(target_arch = "riscv32") && b.rows == 1 && output & 15 != 0;
        if b.shifts.iter().any(|&s| s > 31)
            || (b.weight8 && b.rows != 1)
            || (b.input.as_ptr() as usize | b.row_bytes | b.input_row_stride | b.input_stride)
                & (unit - 1)
                != 0
            || (b.weights.as_ptr() as usize | b.weight_row_stride) & 15 != 0
            || output & (if words { 3 } else { 15 }) != 0
        {
            return false;
        }
        let mut p = Projection {
            rows: positions as u32,
            tiles: (b.row_bytes / unit) as u32,
            input_row_stride: (b.input_row_stride - b.row_bytes) as u32,
            weight_row_stride: (b.weight_row_stride - b.row_bytes * (unit / 2)) as u32,
            channels: b.rows as u32,
            input_step: b.input_stride as u32,
            output_gap: b.output_stride as u32,
            column: u32::from(b.relu),
            ..Projection::default()
        };
        #[cfg(target_arch = "xtensa")]
        for (lane, bytes) in b.biases.chunks_exact(8).enumerate() {
            p.set_lane16(
                lane,
                i64::from_le_bytes(bytes.try_into().unwrap()),
                b.shifts[lane],
            );
        }
        #[cfg(target_arch = "riscv32")]
        {
            // P4 loads eight little-endian i64 biases as sixteen words.
            // All bit patterns are valid and both arrays have 64 bytes.
            p.bias = unsafe { b.biases.as_ptr().cast::<[u32; 16]>().read_unaligned() };
            for (lane, &shift) in b.shifts.iter().enumerate() {
                p.shifts[lane * 2] = shift as i8;
            }
        }
        #[cfg(target_arch = "xtensa")]
        let project = nomi_project_s16;
        // positions() checked the last row of the last window, including
        // gaps, and the final 16-byte store at the end of the band.
        #[cfg(target_arch = "riscv32")]
        let project = if words && b.weight8 {
            nomi_project_s16_w8_words
        } else if words {
            nomi_project_s16_words
        } else if b.weight8 {
            nomi_project_s16_w8
        } else if b.rows == 1 {
            nomi_project_s16
        } else {
            nomi_project_rows_s16
        };
        unsafe { project(&p, b.input.as_ptr(), b.weights.as_ptr(), out.as_mut_ptr()) };
        true
    }
    #[cfg(target_arch = "riscv32")]
    #[inline(never)]
    fn pointwise_layer16(
        &self,
        layer: &nomi::qgraph::wide::PointwiseLayer16<'_>,
        out: &mut [u8],
    ) -> bool {
        let width = layer.input_bytes;
        let pitch = layer.output_bytes;
        let filters = layer.shifts.len();
        let output = out.as_ptr() as usize | pitch;
        if width == 0
            || filters == 0
            || !filters.is_multiple_of(8)
            || pitch / 2 < filters
            || out.is_empty()
            || !out.len().is_multiple_of(pitch)
            || output & 3 != 0
            || (width
                | layer.input.as_ptr() as usize
                | layer.weights.as_ptr() as usize
                | layer.biases.as_ptr() as usize)
                & 15
                != 0
            || layer.shifts.as_ptr() as usize & 7 != 0
            || width.checked_mul(out.len() / pitch) != Some(layer.input.len())
            || width.checked_mul(filters) != Some(layer.weights.len())
            || filters.checked_mul(8) != Some(layer.biases.len())
            || layer.shifts.iter().any(|&s| s > 31)
        {
            return false;
        }
        let shape = [
            (out.len() / pitch) as u32,
            (width / 16) as u32,
            pitch as u32,
            (filters / 8) as u32,
            u32::from(layer.relu),
        ];
        // Every group reads 64 aligned bytes of biases and exactly eight
        // shift bytes. Every output has room for all groups plus its tail.
        let run = if output & 15 == 0 {
            nomi_layer_s16
        } else {
            nomi_layer_s16_words
        };
        unsafe {
            run(
                layer.biases.as_ptr(),
                layer.input.as_ptr(),
                layer.weights.as_ptr(),
                out.as_mut_ptr(),
                layer.shifts.as_ptr(),
                &shape,
            );
        }
        true
    }
    fn pointwise16(&self, ch: &nomi::qgraph::wide::Pointwise16<'_>, out: &mut [u8]) -> bool {
        use nomi::quant::Rounding;
        let n = ch.filter.len();
        // At least eight shift bits make the 40-bit result representable
        // in a signed word before clamping. Every prefix must fit, too.
        if n == 0
            || n > 63 * 16
            || (ch.input.as_ptr() as usize | ch.filter.as_ptr() as usize | n) & 15 != 0
            || ch.input_stride == 0
            || ch.input_stride > n
            || !ch.input_stride.is_multiple_of(16)
            || ch.input.len() < n
            || !(ch.input.len() - n).is_multiple_of(ch.input_stride)
            || !(8..=31).contains(&ch.shift)
            || ch.output_stride < 2
            || (out.as_ptr() as usize | ch.output_stride) & 1 != 0
        {
            return false;
        }
        let pixels = 1 + (ch.input.len() - n) / ch.input_stride;
        if (pixels - 1).checked_mul(ch.output_stride) != out.len().checked_sub(2) || out.len() < 2 {
            return false;
        }
        #[cfg(target_arch = "xtensa")]
        let bias = {
            if ch.rounding != Rounding::HalfUp {
                return false;
            }
            let Some(b) = ch.bias.checked_add(1 << (ch.shift - 1)) else {
                return false;
            };
            b
        };
        #[cfg(target_arch = "riscv32")]
        let bias = {
            if ch.rounding != Rounding::HalfEven {
                return false;
            }
            ch.bias
        };
        if bias.unsigned_abs() >= (1u64 << 39) - ((n as u64 / 2) << 30) {
            return false;
        }
        let params = [
            bias as u32,
            (bias >> 32) as u32,
            (n / 16) as u32,
            ch.shift as u32,
            ch.output_stride as u32,
            pixels as u32,
            if ch.relu { 0 } else { i16::MIN as u32 },
            ch.input_stride.wrapping_sub(n) as u32,
        ];
        // After consuming a complete window, rewind by its overlap with
        // the next one. Every input vector and output halfword is in bounds.
        unsafe {
            nomi_point_s16(
                &params,
                ch.input.as_ptr(),
                ch.filter.as_ptr(),
                out.as_mut_ptr(),
            );
        }
        true
    }

    #[inline(never)]
    fn depthwise16(&self, band: &nomi::qgraph::Depthwise16<'_>, out: &mut [i8]) -> bool {
        use nomi::quant::Rounding;
        let count = band.taps();
        if (band.input.as_ptr() as usize | out.as_ptr() as usize) & 15 != 0
            || !(1..=9).contains(&count)
            || band.shifts.iter().any(|&s| s > 31)
        {
            return false;
        }
        #[cfg(target_arch = "xtensa")]
        if band.rounding != Rounding::HalfUp
            || band.shifts.chunks_exact(8).any(|s| s.iter().any(|&n| n != s[0]))
            // At most nine products of magnitude <= 2^30, plus half a rounding
            // unit, must fit in a signed 40-bit lane with the initial bias.
            || band.biases.chunks_exact(8).any(|b| {
                i64::from_le_bytes(b.try_into().unwrap()).unsigned_abs() >= 1 << 38
            })
        {
            return false;
        }
        #[cfg(target_arch = "riscv32")]
        if band.rounding != Rounding::HalfEven {
            return false;
        }
        #[repr(align(16))]
        struct Taps([i8; 144]);
        let mut taps = Taps([0; 144]);
        let mut params = Projection {
            column: if band.relu { Projection::RELU } else { 0 },
            ..Projection::default()
        };
        for first in (0..band.shifts.len()).step_by(8) {
            for lane in 0..8 {
                let ch = first + lane;
                let shift = band.shifts[ch];
                let bias = i64::from_le_bytes(band.biases[ch * 8..][..8].try_into().unwrap());
                params.set_lane16(lane, bias, shift);
                for t in 0..count {
                    let src = (ch * count + t) * 2;
                    let dst = (t * 8 + lane) * 2;
                    taps.0[dst] = band.weights[src] as i8;
                    taps.0[dst + 1] = band.weights[src + 1] as i8;
                }
            }
            if !band.visit_strips(first, &taps.0, out, |strip, dest| {
                params.set_strip(&strip, dest, true);
                // The caller checked the entire band and the strip keeps
                // all image, weight, and output pitches 16-byte aligned.
                unsafe {
                    #[cfg(target_arch = "riscv32")]
                    if strip.columns == 3
                        && strip.weight_row_stride == 48
                        && matches!(strip.rows, 2 | 3)
                    {
                        let kernel = if strip.rows == 3 {
                            nomi_depth3_s16
                        } else {
                            nomi_depth2_s16
                        };
                        // The visitor emits a single strip per callback.
                        // The final row corrections are never dereferenced.
                        kernel(
                            &params,
                            strip.input.as_ptr(),
                            strip.weights.as_ptr(),
                            dest.as_mut_ptr(),
                            strip.pixels,
                            [1, 0, 0].as_ptr(),
                        );
                        return;
                    }
                    nomi_depth_s16(
                        &params,
                        strip.input.as_ptr(),
                        strip.weights.as_ptr(),
                        dest.as_mut_ptr(),
                    );
                }
            }) {
                return false;
            }
        }
        true
    }

    fn wide_dot(&self, x: &[u8], w: &[u8], widths: [usize; 2]) -> Option<i64> {
        if x.is_empty() || (x.as_ptr() as usize | w.as_ptr() as usize | x.len() | w.len()) & 15 != 0
        {
            return None;
        }
        // Each input and filter span contains an integral number of vectors.
        // Keep every prefix in the signed 40-bit scalar accumulator.
        match widths {
            [1, 1] if x.len() == w.len() && x.len() <= i32::MAX as usize / 16384 => {
                Some(i64::from(unsafe {
                    nomi_dot_s8(x.as_ptr(), w.as_ptr(), x.len() / 16)
                }))
            }
            [2, 2] if x.len() == w.len() => {
                // 63 vectors * 8 products * 2^30 < 2^39, even for -32768.
                let part = |x: &[u8], w: &[u8]| unsafe {
                    nomi_dot_s16(x.as_ptr(), w.as_ptr(), x.len() / 16)
                };
                if x.len() <= 63 * 16 {
                    return Some(part(x, w));
                }
                Some(
                    x.chunks(63 * 16)
                        .zip(w.chunks(63 * 16))
                        .map(|(x, w)| part(x, w))
                        .sum(),
                )
            }
            #[cfg(target_arch = "riscv32")]
            [2, 1] if x.len() / 2 == w.len() && w.len() < 1 << 17 => {
                // 2^17 products of magnitude 2^22 would just exceed 39 bits.
                Some(unsafe { nomi_dot_s16_s8(x.as_ptr(), w.as_ptr(), w.len() / 16) })
            }
            _ => None,
        }
    }

    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn clip16(&self, input: &[u8], out: &mut [u8], low: i16, high: i16) -> bool {
        if input.is_empty()
            || input.len() != out.len()
            || (input.as_ptr() as usize | out.as_ptr() as usize | out.len()) & 15 != 0
        {
            return false;
        }
        #[repr(align(16))]
        struct Bounds([[i16; 8]; 2]);
        let limits = Bounds([[low; 8], [high; 8]]);
        // Both bounds are aligned, and every load and store covers a complete vector.
        unsafe {
            nomi_clip_i16(
                input.as_ptr(),
                out.as_mut_ptr(),
                out.len() / 16,
                limits.0.as_ptr().cast(),
            );
        }
        true
    }

    #[cfg(all(target_arch = "xtensa", feature = "espdl-transformer"))]
    fn bilinear_i8(
        &self,
        rows: &[(&[i8], i8); 4],
        round: nomi::quant::Rounding,
        out: &mut [i8],
    ) -> bool {
        if round != nomi::quant::Rounding::HalfUp
            || out.is_empty()
            || (out.as_ptr().addr() | out.len()) & 15 != 0
            || rows
                .iter()
                .any(|(src, _)| src.len() != out.len() || src.as_ptr().addr() & 15 != 0)
        {
            return false;
        }
        let inputs = rows.map(|(src, _)| src.as_ptr());
        let taps = u32::from_le_bytes(rows.map(|(_, t)| t as u8));
        // Four byte products and the half increment fit each signed
        // 20-bit accumulator. All operands cover the same aligned blocks.
        unsafe {
            nomi_bilinear_q6(out.as_mut_ptr(), out.len() / 16, taps, inputs.as_ptr());
        }
        true
    }

    #[cfg(feature = "espdl-transformer")]
    fn bilinear_q8(
        &self,
        rows: &[(&[i8], u8); 4],
        round: nomi::quant::Rounding,
        out: &mut [i8],
    ) -> bool {
        if (round == nomi::quant::Rounding::HalfUp) != cfg!(target_arch = "xtensa")
            || out.is_empty()
            || (out.len() | out.as_ptr().addr()) & 15 != 0
            || rows
                .iter()
                .any(|(x, _)| x.len() != out.len() || x.as_ptr().addr() & 15 != 0)
        {
            return false;
        }
        // One unsigned coefficient may exceed 127. Use two signed products
        // on the final row: x * (t - 127) + x * 127. Both use the same load.
        let mut rows = *rows;
        if let Some(i) = rows[..3].iter().position(|&(_, t)| t > 127) {
            rows.swap(i, 3);
        }
        if rows[3].1 == 255 || rows[..3].iter().any(|&(_, t)| t > 127) {
            return false;
        }
        rows[3].1 = rows[3].1.wrapping_sub(127);
        let taps = u32::from_le_bytes(rows.map(|(_, t)| t));
        let inputs = rows.map(|(x, _)| x.as_ptr());
        // All vectors are complete. Five signed byte products plus a
        // rounding increment fit even the S3's 20-bit accumulator.
        unsafe {
            nomi_bilinear_q8(out.as_mut_ptr(), out.len() / 16, taps, inputs.as_ptr());
        }
        true
    }

    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn mix_i8(&self, rows: &[(&[i8], i8)], shift: u8, out: &mut [i8]) -> bool {
        if out.is_empty()
            || shift > 31
            || (out.as_ptr() as usize | out.len()) & 15 != 0
            || rows
                .iter()
                .any(|(x, _)| x.len() != out.len() || x.as_ptr() as usize & 15 != 0)
        {
            return false;
        }
        let blocks = out.len() / 16;
        let dst = out.as_mut_ptr();
        let shift = u32::from(shift);
        // Every pointer covers the same number of complete aligned vectors.
        // At most four signed byte products contribute to each i32 lane.
        unsafe {
            match *rows {
                [(x, t)] => nomi_mix_one(dst, blocks, u32::from(t as u8), shift, x.as_ptr()),
                [(a, t), (b, u), (c, v), (d, w)] => {
                    let taps = u32::from_le_bytes([t as u8, u as u8, v as u8, w as u8]);
                    nomi_mix_four(
                        dst,
                        blocks,
                        taps,
                        shift,
                        a.as_ptr(),
                        b.as_ptr(),
                        c.as_ptr(),
                        d.as_ptr(),
                    );
                }
                _ => return false,
            }
        }
        true
    }

    #[cfg(feature = "espdl-transformer")]
    fn row_moments(&self, row: &[i8], wide: bool) -> Option<(i32, i64)> {
        if row.is_empty() || (row.as_ptr() as usize | row.len()) & 15 != 0 {
            return None;
        }
        // Each square is at most 2^30 (INT16) or 2^14 (INT8). Use the
        // 40-bit accumulator only when the entire nonnegative sum fits.
        let kernel = match wide {
            true if row.len() / 2 < 512 => nomi_moments_s16,
            false if row.len() <= 65535 => nomi_moments_s8,
            _ => return None,
        };
        let mut sum = 0;
        // Two passes over the same aligned, complete vectors.
        let squares = unsafe { kernel(row.as_ptr(), row.len() / 16, &mut sum) };
        Some((sum, squares))
    }

    #[cfg(all(target_arch = "xtensa", feature = "espdl-transformer"))]
    fn normalize_row_half_up(
        &self,
        row: &[i8],
        gain: &[u8],
        bias: &[u8],
        out: &mut [i8],
        wide: bool,
        params: [f32; 4],
    ) -> bool {
        let [mean, norm, scale, offset] = params.map(f32::abs);
        let peak = if wide { 32768.0 } else { 128.0 };
        // Bound every lane before FLOOR.S. A spare magnitude bit covers
        // the final half-unit and FP32 rounding. Nonfinite inputs fall back.
        let bound = ((peak + mean) * norm) * (peak * scale) + peak * offset;
        if row.is_empty()
            || gain.len() != row.len()
            || bias.len() != row.len()
            || out.len() != row.len()
            || !bound.is_finite()
            || bound > (1 << 30) as f32
            || (wide
                && (row.len()
                    | row.as_ptr() as usize
                    | gain.as_ptr() as usize
                    | bias.as_ptr() as usize
                    | out.as_ptr() as usize)
                    & 1
                    != 0)
        {
            return false;
        }
        let normalize = if wide { nomi_norm_s16 } else { nomi_norm_s8 };
        // One signed byte or aligned halfword in each buffer per iteration.
        unsafe {
            normalize(
                row.as_ptr(),
                gain.as_ptr(),
                bias.as_ptr(),
                out.as_mut_ptr(),
                &params,
                row.len() >> usize::from(wide),
            );
        }
        true
    }

    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn uses_scaled_norm(&self) -> bool {
        true
    }

    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn normalize_scaled(
        &self,
        row: &[i8],
        affine: &nomi::qgraph::transformer::ScaledNorm<'_>,
        out: &mut [i8],
        stats: [f32; 2],
    ) -> bool {
        let pairs = affine.pairs();
        if pairs.is_empty()
            || !pairs.len().is_multiple_of(4)
            || row.len() != out.len()
            || !stats.iter().all(|x| x.abs() <= (1u64 << 32) as f32)
        {
            return false;
        }
        let normalize = if row.len() == pairs.len() {
            nomi_norm_scaled_s8
        } else if row.len() == pairs.len() * 2
            && (row.as_ptr() as usize | out.as_ptr() as usize) & 1 == 0
        {
            nomi_norm_scaled_s16
        } else {
            return false;
        };
        // Four aligned pairs of FP32 coefficients and four signed input
        // and output samples per iteration. With gains and biases at most
        // 2^47, all intermediate values are finite (same bound as below).
        unsafe {
            normalize(
                row.as_ptr(),
                pairs.as_ptr(),
                out.as_mut_ptr(),
                &stats,
                pairs.len() / 4,
            );
        }
        true
    }

    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn normalize_row(
        &self,
        row: &[i8],
        gain: &[u8],
        bias: &[u8],
        out: &mut [i8],
        wide: bool,
        params: [f32; 4],
    ) -> bool {
        // Rule out NaNs once per row. With |params| <= 2^32 and signed
        // samples <= 2^15 in magnitude, the product is at most
        // 2^33 * 2^32 * 2^15 * 2^32 = 2^112. Adding the scaled bias
        // cannot overflow FP32. The portable path handles all other cases.
        const LIMIT: f32 = (1u64 << 32) as f32;
        let block = if wide { 8 } else { 4 };
        if row.is_empty()
            || !row.len().is_multiple_of(block)
            || gain.len() != row.len()
            || bias.len() != row.len()
            || out.len() != row.len()
            || !params.iter().all(|x| x.abs() <= LIMIT)
            || (wide
                && (row.as_ptr() as usize
                    | gain.as_ptr() as usize
                    | bias.as_ptr() as usize
                    | out.as_ptr() as usize)
                    & 1
                    != 0)
        {
            return false;
        }
        let normalize = if wide { nomi_norm_s16 } else { nomi_norm_s8 };
        // Four signed bytes or four aligned halfwords per iteration.
        // All four buffers cover the same number of complete blocks.
        unsafe {
            normalize(
                row.as_ptr(),
                gain.as_ptr(),
                bias.as_ptr(),
                out.as_mut_ptr(),
                &params,
                row.len() / block,
            );
        }
        true
    }

    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn rotary_row(&self, input: &[i8], cos: &[u8], sin: &[u8], out: &mut [i8], shift: u8) -> bool {
        let width = input.len();
        if width == 0
            || out.len() != width
            || cos.len() != width
            || sin.len() != width
            || !(1..=31).contains(&shift)
            || (width | cos.as_ptr() as usize | sin.as_ptr() as usize) & 15 != 0
            || (input.as_ptr() as usize | out.as_ptr() as usize) & 7 != 0
        {
            return false;
        }
        let (x, y) = input.split_at(width / 2);
        let (real, imag) = out.split_at_mut(width / 2);
        // Each iteration consumes eight pairs of bytes, two aligned
        // vectors of halfwords, and writes exactly eight bytes per half.
        unsafe {
            nomi_rotary_row(
                x.as_ptr(),
                y.as_ptr(),
                real.as_mut_ptr(),
                imag.as_mut_ptr(),
                cos.as_ptr(),
                sin.as_ptr(),
                shift.into(),
                width / 16,
            );
        }
        true
    }

    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn attention_dots(&self, query: &[i8], keys: &[i8], wide: bool, dots: &mut [i32]) -> bool {
        if dots.is_empty() || query.len().checked_mul(dots.len()) != Some(keys.len()) {
            return false;
        }
        let (dot, mask) = match (wide, query.len()) {
            (false, 64) => (nomi_dots_64 as unsafe extern "C" fn(_, _, _, _), 15),
            (false, 24) => (nomi_dots_24 as unsafe extern "C" fn(_, _, _, _), 7),
            (true, 48) => (nomi_dots_24_s16 as unsafe extern "C" fn(_, _, _, _), 15),
            _ => return false,
        };
        if (query.as_ptr() as usize | keys.as_ptr() as usize) & mask != 0 {
            return false;
        }
        // Each row consists of three 64-bit loads or 3/4 full vectors.
        // Even 24 products of 2^30 fit in the signed 40-bit accumulator.
        unsafe { dot(query.as_ptr(), keys.as_ptr(), dots.as_mut_ptr(), dots.len()) };
        true
    }

    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn attention_scores16(
        &self,
        q: &[i8],
        keys: &[i8],
        scores: &mut [i32],
        scale: f32,
        peak: f32,
    ) -> Option<f32> {
        if q.len() != 48
            || scores.is_empty()
            || scores.len().checked_mul(48) != Some(keys.len())
            || (q.as_ptr() as usize | keys.as_ptr() as usize) & 15 != 0
            || !scale.is_finite()
        {
            return None;
        }
        // Each row spans three aligned vectors. The 24 signed products
        // fit in XACC, and one FP32 score is stored per key.
        Some(f32::from_bits(unsafe {
            nomi_scores_24_s16(
                q.as_ptr(),
                keys.as_ptr(),
                scores.as_mut_ptr(),
                scores.len(),
                scale.to_bits(),
                peak.to_bits(),
            )
        }))
    }

    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn attention_logits(&self, dots: &mut [i32], scale: f32, previous: f32) -> Option<f32> {
        if dots.is_empty() || !dots.len().is_multiple_of(4) || !scale.is_finite() {
            return None;
        }
        // Each iteration converts four aligned words, replacing their
        // contents with the corresponding FP32 bits before advancing.
        Some(f32::from_bits(unsafe {
            nomi_attention_logits(
                dots.as_mut_ptr(),
                scale.to_bits(),
                previous.to_bits(),
                dots.len() / 4,
            )
        }))
    }

    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    #[inline(never)]
    fn attention_group(&self, group: &mut nomi::qgraph::attention::ByteGroup<'_>) -> bool {
        let buffers = group.queries.as_ptr().addr()
            | group.acc.as_ptr().addr()
            | group.dots.as_ptr().addr()
            | group.factors.as_ptr().addr();
        let Some(strip) = Self::panel_strip(group.keys, group.values, group.shift, buffers) else {
            return false;
        };
        if group.bounds.is_empty() {
            // The strip covers every panel and all vector bases are aligned.
            unsafe {
                self.group_panels::<false>(group, strip);
            }
        } else if group.bounds.len() + 1 == group.keys.len()
            && group.bounds.as_ptr().addr() & 15 == 0
        {
            // Each entry adds two aligned 64-channel rows after panel 0.
            unsafe {
                self.group_panels::<true>(group, strip);
            }
        } else {
            return false;
        }
        true
    }
    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn attention_bounds(&self, keys: &[[i8; 4096]], bounds: &mut [[i8; 128]]) -> bool {
        if keys.is_empty()
            || keys.len() != bounds.len()
            || (keys.as_ptr().addr() | bounds.as_ptr().addr()) & 15 != 0
        {
            return false;
        }
        // One 4096-byte source and one aligned 128-byte destination per panel.
        unsafe {
            nomi_key_bounds(keys.as_ptr().cast(), bounds.as_mut_ptr().cast(), keys.len());
        }
        true
    }
    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    #[inline(never)]
    fn attention_panels(&self, panels: &mut nomi::qgraph::attention::BytePanels<'_>) -> bool {
        let buffers = panels.query.as_ptr().addr()
            | panels.acc.as_ptr().addr()
            | panels.dots.as_ptr().addr()
            | panels.factors.as_ptr().addr();
        let Some(strip) = Self::panel_strip(panels.keys, panels.values, panels.shift, buffers)
        else {
            return false;
        };
        let mut values = panels.values.as_ptr();
        for k in panels.keys {
            // The strip and all panel buffers were checked above.
            unsafe {
                self.attention_panel(panels, k, values, strip);
                values = values.add(1024);
            }
        }
        true
    }

    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn attention_project(
        &self,
        x: &[i8],
        weights: &[i8],
        stride: usize,
        sums: &mut [i32],
        add: bool,
    ) -> bool {
        if add
            && x.len() == 1
            && sums.len() == 64
            && weights.len() >= 16
            && stride >= 16
            && stride <= (weights.len() - 16) / 3
            && (weights.as_ptr() as usize | sums.as_ptr() as usize | stride) & 15 == 0
        {
            // Four complete, aligned 16-byte strips and 16 sums per strip.
            unsafe {
                nomi_attention_add_one(
                    i32::from(x[0]),
                    weights.as_ptr(),
                    sums.as_mut_ptr(),
                    stride,
                );
            }
            return true;
        }
        if x.len() != 64
            || sums.len() != 64
            || stride < 1024
            || weights.len() < 1024
            || stride > (weights.len() - 1024) / 3
            || (x.as_ptr() as usize | weights.as_ptr() as usize | sums.as_ptr() as usize | stride)
                & 15
                != 0
        {
            return false;
        }
        // Four aligned 1024-byte groups, four aligned 16-word outputs.
        // The attention row bound includes all partial sums.
        unsafe {
            nomi_attention_project64(
                x.as_ptr(),
                weights.as_ptr(),
                sums.as_mut_ptr(),
                stride - 1024,
                u32::from(add),
            );
        }
        true
    }

    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn attention_scores_sparse(
        &self,
        dots: &[i32],
        previous: i32,
        shift: u8,
        scores: &[u32; 256],
        factors: &mut [i8],
        zero_distance: u32,
    ) -> Option<(i32, u32)> {
        if dots.is_empty()
            || dots.len() > 64
            || dots.len() != factors.len()
            || shift > 21
            || (dots.as_ptr() as usize | factors.as_ptr() as usize | dots.len()) & 15 != 0
        {
            return None;
        }
        // Complete aligned tiles. Gather indices clamp to 0..=255.
        // The caller supplies a read-only table of signed byte magnitudes.
        let result = unsafe {
            nomi_byte_scores(
                previous,
                dots.as_ptr(),
                scores.as_ptr(),
                factors.as_mut_ptr(),
                dots.len() / 16,
                u32::from(shift),
                zero_distance,
            )
        };
        Some((result as i32, (result >> 32) as u32))
    }

    #[cfg(all(
        target_arch = "riscv32",
        feature = "espdl-transformer",
        feature = "esp32p4-fp"
    ))]
    fn attention_rescale(&self, acc: &mut [i32], scale: f32) -> bool {
        // A finite multiplier and an i32 cannot produce a NaN. Saturation
        // of out-of-range results agrees with Rust's float-to-int cast.
        if acc.is_empty() || !acc.len().is_multiple_of(4) || !scale.is_finite() {
            return false;
        }
        // The kernel reads and overwrites four aligned words per iteration.
        unsafe { nomi_attention_rescale(acc.as_mut_ptr(), scale.to_bits(), acc.len() / 4) };
        true
    }

    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn weighted_sum(&self, acc: &mut [i32], factors: &[i8], values: &[i8]) -> bool {
        if acc.is_empty()
            || factors.is_empty()
            || acc.len().checked_mul(factors.len()) != Some(values.len())
            || (acc.as_ptr() as usize | factors.as_ptr() as usize | factors.len()) & 15 != 0
        {
            return false;
        }
        if acc.len() == 24 && (values.as_ptr() as usize) & 7 == 0 {
            // Two complete QACC halves followed by one eight-lane tail.
            // Every row is 8-byte aligned, including the final tail.
            unsafe {
                nomi_weighted_sum_24(
                    acc.as_mut_ptr(),
                    factors.as_ptr(),
                    values.as_ptr(),
                    factors.len() / 16,
                )
            };
            return true;
        }
        if (values.as_ptr() as usize | acc.len()) & 15 != 0 {
            return false;
        }
        // The attention token bound covers all partial sums. The width is the
        // stride between value vectors, and all rows and lanes are complete.
        unsafe {
            nomi_weighted_sum(
                acc.as_mut_ptr(),
                factors.as_ptr(),
                values.as_ptr(),
                acc.len(),
                factors.len() / 16,
            )
        };
        true
    }

    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn weighted_sum16(&self, totals: &mut [i64], factors: &[u32], values: &[i8]) -> bool {
        weighted_sums16(totals, factors, values, None)
    }

    #[cfg(all(target_arch = "riscv32", feature = "espdl-transformer"))]
    fn weighted_blocks16(
        &self,
        totals: &mut [i64],
        factors: &[u32],
        values: &[i8],
        block_bytes: usize,
    ) -> bool {
        weighted_sums16(totals, factors, values, Some(block_bytes))
    }

    #[cfg(target_arch = "riscv32")]
    #[inline(never)]
    fn pointwise_prefix(&self, layer: &nomi::qgraph::PointwiseLayer<'_>, out: &mut [i8]) -> bool {
        let ic = layer.input_channels;
        let oc = layer.shifts.len();
        if layer.rounding != nomi::quant::Rounding::HalfEven
            || layer.lut.is_some_and(|t| !t.is_relu())
            || ic == 0
            || oc < 16
            || out.is_empty()
            || (oc | out.as_ptr() as usize) & 1 != 0
            || !out.len().is_multiple_of(oc)
            || (ic
                | layer.input.as_ptr() as usize
                | layer.weights.as_ptr() as usize
                | layer.bias.as_ptr() as usize
                | layer.shifts.as_ptr() as usize)
                & 15
                != 0
            || layer.bias.len() != oc
            || ic.checked_mul(oc) != Some(layer.weights.len())
            || (out.len() / oc).checked_mul(ic) != Some(layer.input.len())
        {
            return false;
        }
        let shape = [
            (out.len() / oc) as u32,
            (ic / 16) as u32,
            oc as u32,
            (oc / 16) as u32,
            u32::from(layer.lut.is_some()),
        ];
        // Each full group has 16 biases, shifts and input-sized filters.
        // The eight halfword stores end before any partial group.
        unsafe {
            nomi_layer_s8_pairs(
                layer.bias.as_ptr(),
                layer.input.as_ptr(),
                layer.weights.as_ptr(),
                out.as_mut_ptr(),
                layer.shifts.as_ptr(),
                &shape,
            );
        }
        true
    }

    #[inline(never)]
    fn pointwise_layer(&self, layer: &nomi::qgraph::PointwiseLayer<'_>, out: &mut [i8]) -> bool {
        let ic = layer.input_channels;
        let oc = layer.shifts.len();
        #[cfg(target_arch = "xtensa")]
        let (mode, record_width) = (nomi::quant::Rounding::HalfUp, 17);
        #[cfg(target_arch = "riscv32")]
        let (mode, record_width) = (nomi::quant::Rounding::HalfEven, 16);
        if layer.rounding != mode
            || out.is_empty()
            || ic == 0
            || oc == 0
            || !out.len().is_multiple_of(oc)
            || (ic
                | oc
                | out.as_ptr() as usize
                | layer.input.as_ptr() as usize
                | layer.weights.as_ptr() as usize)
                & 15
                != 0
            || layer.bias.len() != oc / 16 * record_width
            || ic.checked_mul(oc) != Some(layer.weights.len())
            || (out.len() / oc).checked_mul(ic) != Some(layer.input.len())
        {
            return false;
        }
        let (lookup, column) = Projection::activation(layer.lut);
        if layer.lut.is_some() && lookup.is_null() && column != Projection::RELU {
            return false;
        }
        let blocks = layer
            .bias
            .chunks_exact(record_width)
            .zip(layer.shifts.as_chunks::<16>().0);
        #[cfg(target_arch = "xtensa")]
        if !blocks.clone().all(|(b, shifts)| {
            let s = shifts[0];
            (0..=19).contains(&s)
                && shifts.iter().all(|&v| v == s)
                && b[16] as u32 == u32::MAX
                && b[..16].iter().all(|&v| {
                    v.checked_add((1 << s) / 2)
                        .is_some_and(|v| (-524287..=524287).contains(&v))
                })
        }) {
            return false;
        }
        let pixels = out.len() / oc;
        let mut params = Projection {
            tiles: (ic / 16) as u32,
            input_step: ic as u32,
            output_gap: (oc - 16) as u32,
            lookup,
            column,
            ..Projection::default()
        };
        for (block, (record, shift)) in blocks.enumerate() {
            let base = block * 16;
            let bias: &[i32; 16] = record[..16].try_into().unwrap();
            params.set_scales(bias, shift);
            params.output_end = out[(pixels - 1) * oc + base + 16..].as_ptr();
            // Each pixel and each bank of ic×16 weights is aligned and
            // complete. Stop after the last sixteen lanes of this block.
            unsafe {
                nomi_point_strip16(
                    &params,
                    layer.input.as_ptr(),
                    layer.weights[base * ic..].as_ptr(),
                    out[base..].as_mut_ptr(),
                    pixels,
                );
            }
        }
        true
    }

    #[inline(never)]
    fn depthwise_line(&self, layer: &nomi::qgraph::DepthwiseLine<'_>, out: &mut [i8]) -> bool {
        let c = layer.shifts.len();
        let pitch = layer.pitch;
        let taps = layer.taps;
        if !(2..=7).contains(&taps)
            || c == 0
            || pitch < c
            || out.is_empty()
            || (c
                | pitch
                | layer.weights.as_ptr() as usize
                | layer.input.as_ptr() as usize
                | out.as_ptr() as usize)
                & 15
                != 0
            || !out.len().is_multiple_of(c)
            || layer.bias.len() != c
            || c.checked_mul(taps) != Some(layer.weights.len())
            || (taps - 1)
                .checked_mul(pitch)
                .and_then(|v| out.len().checked_add(v))
                != Some(layer.input.len())
        {
            return false;
        }
        let blocks = layer
            .bias
            .as_chunks::<16>()
            .0
            .iter()
            .zip(layer.shifts.as_chunks::<16>().0);
        #[cfg(target_arch = "xtensa")]
        if layer.rounding != nomi::quant::Rounding::HalfUp
            || !blocks.clone().all(|(b, s)| {
                let shift = s[0];
                (0..=19).contains(&shift)
                    && *s == [shift; 16]
                    && b.iter().all(|v| {
                        v.checked_add((1 << shift) / 2)
                            .is_some_and(|v| v.unsigned_abs() <= 524287 - taps as u32 * 16384)
                    })
            })
        {
            return false;
        }
        #[cfg(target_arch = "riscv32")]
        if layer.rounding != nomi::quant::Rounding::HalfEven
            || !layer.shifts.iter().all(|v| (0..=31).contains(v))
            || !layer
                .bias
                .iter()
                .all(|v| v.unsigned_abs() <= i32::MAX as u32 - taps as u32 * 16384)
        {
            return false;
        }
        // nomi_depth_rows16 advances after each non-final tap. The
        // final load stays put; the next window is one pixel to the right.
        let mut params = Projection {
            rows: 1,
            tiles: taps as u32,
            channels: pitch as u32,
            input_step: (c as u32).wrapping_sub(((taps - 1) * pitch) as u32),
            output_gap: (c - 16) as u32,
            column: if layer.relu { Projection::RELU } else { 0 },
            ..Projection::default()
        };
        let pixels = out.len() / c;
        for (i, (b, s)) in blocks.enumerate() {
            params.set_scales(b, s);
            let base = i * 16;
            // The final vector ends at (pixels-1)*c + (taps-1)*pitch
            // + base + 16, bounded by the checked input length above.
            unsafe {
                nomi_depth_rows16(
                    &params,
                    layer.input[base..].as_ptr(),
                    layer.weights[base * taps..].as_ptr(),
                    out[base..].as_mut_ptr(),
                    pixels,
                );
            }
        }
        true
    }

    fn depthwise_3x3(&self, layer: &nomi::qgraph::Depthwise3x3<'_>, out: &mut [i8]) -> bool {
        depth::run(layer, out)
    }

    fn convolve(&self, block: &nomi::qgraph::ConvBlock<'_>, out: &mut [i8]) -> bool {
        if !block.supports_aligned_strips(out) {
            #[cfg(target_arch = "riscv32")]
            if block.lanes() == 16
                && (block.output_channels() | out.as_ptr() as usize) & 1 == 0
                && block.filter_geometry()[..2] == [1, 1]
                && block.supports_padded_windows()
                && let Some(mut params) = Projection::new(&block.channels, None)
                && (block.channels.lut.is_none() || !params.needs_software_lut())
            {
                return block.visit_padded_windows(out, |strip, dest| {
                    params.set_strip(&strip, dest, false);
                    // Full aligned input and weight vectors, with exactly
                    // eight halfword stores per pixel on an even pitch.
                    unsafe {
                        nomi_point_pairs16(
                            &params,
                            strip.input.as_ptr(),
                            strip.weights.as_ptr(),
                            dest.as_mut_ptr(),
                        );
                    }
                });
            }
            let done = compact_projection(block, out);
            // Release the direct projection's parameter blocks before
            // gathering a patch and unpacking partial sums on S3.
            #[cfg(target_arch = "xtensa")]
            if !done && block.supports_compact_patches(out) {
                return s3::compact_parts(block, out);
            }
            return done;
        }
        aligned_projection(block, out)
    }

    #[inline(never)]
    fn convolve_partial(&self, block: &nomi::qgraph::ConvBlock<'_>, out: &mut [i8]) -> bool {
        if block.channels.lut.is_some_and(|table| !table.is_relu()) {
            return false;
        }
        #[cfg(target_arch = "xtensa")]
        let projection =
            s3::partial_bias(block).map(|bias| Projection::with_bias(&block.channels, bias));
        #[cfg(target_arch = "riscv32")]
        let projection = Projection::new(&block.channels, None);
        let Some(mut params) = projection else {
            return false;
        };
        if block.is_depthwise() && block.filter_geometry()[..2] == [3, 3] {
            let lanes = block.lanes();
            return block.visit_partial_strip_rows(out, |strip, dest, grid| {
                // Only complete windows have 9 contiguous weight vectors.
                // The last block reads and writes exactly 8 bytes per pixel.
                unsafe {
                    if strip.rows == 3 && strip.columns == 3 {
                        params.input_row_stride = strip.input_row_stride as u32;
                        params.channels = strip.input_channels as u32;
                        params.input_step = strip.input_pixel_stride as u32;
                        params.output_gap = (strip.output_pixel_stride - lanes) as u32;
                        params.depth3(&strip, dest, grid, Some(lanes));
                    } else {
                        debug_assert_eq!(grid.count, 1);
                        params.partial_depth(&strip, dest, lanes);
                    }
                }
            });
        }
        block.visit_partial_strips(out, |strip, dest, lanes| {
            if block.is_depthwise() {
                // The strip slices contain each visible tap and all live lanes.
                unsafe { params.partial_depth(&strip, dest, lanes) };
                return;
            }
            params.output_gap = (strip.output_pixel_stride - lanes) as u32;
            params.output_end = dest.as_ptr_range().end;
            params.channels = strip.input_channels as u32;
            let kernel = if lanes == 8 {
                nomi_point8in_partial8
            } else {
                nomi_point8in_partial16
            };
            // Each input and output is 8-byte aligned. The final block
            // reads eight weights per tap and writes only eight activations.
            unsafe {
                kernel(
                    &params,
                    strip.input.as_ptr(),
                    strip.weights.as_ptr(),
                    dest.as_mut_ptr(),
                );
            }
        })
    }

    #[inline(never)]
    fn padded_windows(&self, block: &nomi::qgraph::ConvBlock<'_>, out: &mut [i8]) -> bool {
        if !block.supports_padded_windows() || out.is_empty() {
            return false;
        }
        #[cfg(target_arch = "xtensa")]
        let projection = s3::convolution_bias(block, out.len(), false)
            .map(|bias| Projection::with_bias(&block.channels, bias));
        #[cfg(target_arch = "riscv32")]
        let projection = Projection::new(&block.channels, None);
        let Some(mut params) = projection else {
            return false;
        };
        #[repr(align(16))]
        struct Lanes([i8; 16]);
        let mut result = Lanes([0; 16]);
        #[cfg(target_arch = "riscv32")]
        let single = (block.output_channels() == 1
            && block.filter_geometry() == [2, 2, 16]
            && block.channels.lut.is_none_or(Lookup::is_relu))
        .then(|| {
            // Extract the one real coefficient per tap once for this band.
            #[repr(align(16))]
            struct Filter([i8; 64]);
            Filter(core::array::from_fn(|i| block.channels.weights[16 * i]))
        });
        block.visit_padded_windows(out, |strip, cells| {
            #[cfg(target_arch = "riscv32")]
            if let Some(filter) = &single
                && strip.rows == 2
                && strip.columns == 2
            {
                params.rows = strip.pixels as u32;
                params.input_row_stride = strip.input_row_stride as u32;
                params.input_step = strip.input_pixel_stride as u32;
                params.output_gap = strip.output_pixel_stride as u32;
                // Two consecutive 16-byte samples per row. The strip
                // includes the final full window and its one-byte store.
                unsafe {
                    nomi_single_2x2(
                        &params,
                        strip.input.as_ptr(),
                        filter.0.as_ptr(),
                        cells.as_mut_ptr(),
                    );
                }
                return;
            }
            params.rows = strip.rows as u32;
            params.tiles = (strip.columns * (strip.input_channels / 16)) as u32;
            params.input_row_stride = strip.input_row_stride as u32;
            params.weight_row_stride = strip.weight_row_stride as u32;
            let lanes = cells.len() - (strip.pixels - 1) * strip.output_pixel_stride;
            for (index, cell) in cells.chunks_mut(strip.output_pixel_stride).enumerate() {
                // Each row spans complete 16-byte vectors. Only the live
                // channels of this projection are copied into the image.
                unsafe {
                    nomi_dense16(
                        &params,
                        strip.input[index * strip.input_pixel_stride..].as_ptr(),
                        strip.weights.as_ptr(),
                        result.0.as_mut_ptr(),
                    );
                }
                let dst = &mut cell[..lanes];
                if let Some(table) = block.channels.lut.filter(|_| params.needs_software_lut()) {
                    for (o, &x) in dst.iter_mut().zip(&result.0) {
                        *o = table.apply(x);
                    }
                } else {
                    dst.copy_from_slice(&result.0[..lanes]);
                }
            }
        })
    }

    // Keep padded-filter temporaries out of the compact-filter worker stack.
    #[inline(never)]
    fn gathered(&self, block: &nomi::qgraph::GatheredBlock<'_>, out: &mut [i8]) -> bool {
        let weights = block.channels.weights;
        if weights.as_ptr() as usize & 15 != 0 {
            return false;
        }
        let band = block.pointwise_band_small(out);
        if block.channels.lut.is_none_or(Lookup::is_relu)
            && let Some(band) = band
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
                // stores only the aligned, live channels owned by this block.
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
        #[repr(align(16))]
        struct Lanes([i8; 16]);
        let mut result = Lanes([0; 16]);
        params.rows = 1;
        params.tiles = (weights.len() / 256) as u32;
        block.visit_with_kernel_strips(
            out,
            |region, shape, stride, lanes, cells| {
                params.project_strip(&block.channels, region, shape, stride, lanes, cells)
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
        let Some(mut params) = Projection::joined(block) else {
            return false;
        };
        params.rows = parts as u32;
        // The S3 can skip every tile loop for three single-vector inputs.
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
        let Some(mut prefix) = Projection::joined(block) else {
            return false;
        };
        prefix.tiles = segments[low].tiles;
        let mut fine = prefix;
        fine.input_step = channels[high] as u32;
        // An odd channel count moves the vector start from pixel to pixel.
        // Keep the PIE stores aligned even for e.g. a 65-channel detection head.
        #[repr(align(16))]
        struct Pair([i8; 32]);
        let mut pair = Pair([0; 32]);
        let direct = oc.is_multiple_of(16) && out.as_ptr() as usize & 15 == 0;
        fine.output_gap = if direct { (oc - 16) as u32 } else { 0 };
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
                let dest = if direct { &mut *cells } else { &mut pair.0[..] };
                fine.output_end = dest.as_ptr_range().end;
                unsafe {
                    nomi_point_strip16(
                        &fine,
                        input.as_ptr(),
                        filters[high].as_ptr(),
                        dest.as_mut_ptr(),
                        2,
                    )
                };
                if !direct {
                    cells[..16].copy_from_slice(&pair.0[..16]);
                    cells[oc..].copy_from_slice(&pair.0[16..]);
                }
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
        let mut raw = core::mem::MaybeUninit::<s3::Packed>::uninit();
        #[cfg(target_arch = "xtensa")]
        for (index, tile) in x.chunks(_limit.clamp(1, 4095) * 16).enumerate() {
            let start = index * _limit.clamp(1, 4095) * 256;
            // Each call reads tile.len() inputs and 16 times as many weights.
            // The two QACC stores initialize both sets of five words. The
            // padding between halves is never part of a lane.
            unsafe {
                nomi_mac16(
                    raw.as_mut_ptr().cast(),
                    tile.as_ptr(),
                    weights[start..].as_ptr(),
                    tile.len() / 16,
                );
                raw.assume_init_ref().add_to(sums);
            };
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

// Direct strips and gathered patches need independent scratch. Keep
// the strip parameters off the S3 worker stack while gathering.
#[cfg_attr(target_arch = "xtensa", inline(never))]
fn aligned_projection(block: &nomi::qgraph::ConvBlock<'_>, out: &mut [i8]) -> bool {
    let half_vector = block.filter_geometry()[2] % 16 == 8;
    #[cfg(target_arch = "xtensa")]
    let projection = s3::convolution_bias(block, out.len(), half_vector)
        .map(|bias| Projection::with_bias(&block.channels, bias));
    #[cfg(target_arch = "riscv32")]
    let projection = Projection::new(&block.channels, None);
    let Some(mut params) = projection else {
        #[cfg(target_arch = "xtensa")]
        return s3::spatial_parts(block, out) || s3::pointwise_pixels(block, out);
        #[cfg(target_arch = "riscv32")]
        return false;
    };
    let depthwise = block.is_depthwise();
    let direct3 = depthwise
        && block.filter_geometry()[..2] == [3, 3]
        && params.lookup.is_null()
        && (block.channels.lut.is_none() || !params.needs_software_lut());
    if direct3 {
        return block.visit_strip_rows(out, |strip, dest, grid| {
            params.set_strip(&strip, dest, true);
            // Only complete 3x3 windows can repeat across rows.
            // Each clipped edge is one horizontal or vertical run.
            unsafe {
                if strip.rows == 3 && strip.columns == 3 {
                    params.depth3(&strip, dest, grid, None);
                } else {
                    debug_assert_eq!(grid.count, 1);
                    params.depth_strip(&strip, dest);
                }
            }
        });
    }
    block.visit_batched_strips(out, |strip, dest| {
        params.set_strip(&strip, dest, depthwise);
        // The strip ends exactly after the last sixteen output lanes.
        // Each step starts at the same clipped filter geometry.
        unsafe {
            if depthwise {
                params.depth_strip(&strip, dest);
            } else if half_vector {
                nomi_point8in_strip16(
                    &params,
                    strip.input.as_ptr(),
                    strip.weights.as_ptr(),
                    dest.as_mut_ptr(),
                );
            } else {
                params.dense_strip(&strip, dest);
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

// Read complete windows directly when the row kernel fits the compact
// weights. For other pixels gather the patch and carry the accumulator into
// a final overlapping vector. Zero its leading input lanes so each tap
// contributes exactly once without extra weight rows.
#[inline(never)]
fn compact_projection(block: &nomi::qgraph::ConvBlock<'_>, out: &mut [i8]) -> bool {
    let weights = block.channels.weights;
    if !block.supports_compact_patches(out) || (weights.as_ptr() as usize & 15) != 0 {
        return false;
    }
    #[cfg(target_arch = "xtensa")]
    let projection =
        s3::compact_bias(block, out.len()).map(|p| Projection::with_bias(&block.channels, p));
    #[cfg(target_arch = "riscv32")]
    let projection = Projection::new(&block.channels, None);
    let Some(mut projection) = projection else {
        return false;
    };
    projection.rows = 1;
    projection.tiles = (weights.len() / 256) as u32;
    let tail = weights.len() / 16 % 16;
    let mut last = projection;
    last.tiles = 1;
    #[repr(align(16))]
    struct Vector([i8; 16]);
    let mut suffix = Vector([0; 16]);
    let mut result = Vector([0; 16]);
    block.visit_compact_strips(
        out,
        |region, shape, stride, lanes, cells| {
            // The compact layout has no padding for an extra filter load.
            // Accept only rows whose last vector needs exactly 3, 5 or 9 taps.
            let row = shape[1] * shape[2];
            row >= 16
                && matches!(row % 16, 3 | 5 | 9)
                && projection.project_strip(&block.channels, region, shape, stride, lanes, cells)
        },
        |input, cell| {
            // All full tiles, the final sixteen weight rows and the aligned
            // scratch are inside their respective slices, including at borders.
            unsafe {
                if tail == 0 {
                    nomi_dense16(
                        &projection,
                        input.as_ptr(),
                        weights.as_ptr(),
                        result.0.as_mut_ptr(),
                    );
                } else {
                    let start = input.len() - tail;
                    suffix.0[16 - tail..].copy_from_slice(&input[start..]);
                    nomi_prefix16(
                        &projection,
                        input.as_ptr(),
                        weights.as_ptr(),
                        last.bias.as_mut_ptr(),
                    );
                    nomi_dense16(
                        &last,
                        suffix.0.as_ptr(),
                        weights[weights.len() - 256..].as_ptr(),
                        result.0.as_mut_ptr(),
                    );
                }
            }
            if let Some(table) = block
                .channels
                .lut
                .filter(|_| projection.needs_software_lut())
            {
                for v in &mut result.0 {
                    *v = table.apply(*v);
                }
            }
            cell.copy_from_slice(&result.0);
        },
    )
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
        || !out.len().is_multiple_of(oc)
        || block.base.checked_add(16).is_none_or(|end| end > oc)
        || block.channels.weights.as_ptr() as usize & 15 != 0
        || !block.base.is_multiple_of(16)
        || (low.is_none() && (!oc.is_multiple_of(16) || out.as_ptr() as usize & 15 != 0))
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
        expected_weights = n
            .checked_mul(16)
            .and_then(|len| expected_weights.checked_add(len))?;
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
#[derive(Clone, Copy, Default)]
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
    fn project_strip(
        &self,
        channels: &nomi::qgraph::ChannelBlock<'_>,
        region: nomi::qgraph::SmallStrip<'_>,
        shape: [usize; 3],
        stride: usize,
        lanes: usize,
        cells: &mut [i8],
    ) -> bool {
        let weights = channels.weights;
        let strip = SmallStrip {
            input: region.input.as_ptr().wrapping_add(region.offset),
            pitch: region.pitch,
            step: region.step,
            output: cells.as_mut_ptr(),
            end: cells.as_mut_ptr_range().end,
            output_gap: stride - lanes,
            rows: shape[0],
            row_bytes: shape[1] * shape[2],
            lanes,
        };
        // Geometry covers both aligned loads in the original allocation.
        unsafe {
            let kernel = match shape {
                [3, 3, 3] if stride.is_multiple_of(16) => nomi_rgb_strip16,
                #[cfg(target_arch = "xtensa")]
                [3, 3, 3] if self.lookup.is_null() => nomi_rgb_partial,
                #[cfg(target_arch = "xtensa")]
                [3, 3, 1] if self.lookup.is_null() => nomi_gray_strip,
                #[cfg(target_arch = "riscv32")]
                [3, 3, 1] if lanes == 8 => nomi_gray_strip8,
                #[cfg(target_arch = "riscv32")]
                [3, 3, 1] => nomi_gray_strip16,
                #[cfg(target_arch = "riscv32")]
                [3, 3, 3] if lanes == 8 => nomi_rgb_strip8,
                #[cfg(target_arch = "riscv32")]
                [3, 3, 3] => nomi_rgb_strip16_split,
                [3, 3, 8] => nomi_8in_strip16,
                [3, 3, 16] => nomi_16in_strip8,
                [2, 2, 8] => nomi_8in_2x2_strip16,
                [2, 2, 16] => nomi_16in_2x2_strip8,
                [kh, kw, ic]
                    if matches!(lanes, 1 | 3 | 16)
                        && self.column <= Projection::RELU
                        && kw * ic >= 16
                        && matches!((kw * ic) % 16, 1 | 3 | 5 | 9) =>
                {
                    // A row ends with 1, 3, 5 or 9 taps. The one-tap
                    // case preloads one padded vector after the row.
                    let width = kw * ic;
                    if width % 16 == 1 && kh * width * 16 == weights.len() {
                        return false;
                    }
                    nomi_unaligned_strip
                }
                _ => return false,
            };
            kernel(self, &strip, weights.as_ptr());
        }
        if let Some(table) = channels.lut.filter(|_| self.needs_software_lut()) {
            for cell in cells.chunks_mut(stride) {
                for v in &mut cell[..lanes] {
                    *v = table.apply(*v);
                }
            }
        }
        true
    }

    // The caller preflights all S3 output blocks before writing any pixels.
    #[inline(always)]
    fn set_scales(&mut self, bias: &[i32; 16], shifts: &[i8; 16]) {
        #[cfg(target_arch = "riscv32")]
        {
            self.bias = bias.map(|v| v as u32);
        }
        #[cfg(target_arch = "xtensa")]
        {
            self.bias = nomi::qgraph::rounded_bias(bias, shifts[0] as u8).unwrap().1;
        }
        self.shifts = *shifts;
    }

    fn set_lane16(&mut self, lane: usize, bias: i64, shift: u8) {
        #[cfg(target_arch = "xtensa")]
        {
            self.shifts[0] = shift as i8;
            let bytes = (bias + (1i64 << shift) / 2).to_le_bytes();
            // Each 160-bit QACC half occupies two aligned loads.
            let start = (lane / 4) * 32 + (lane % 4) * 5;
            for (i, &b) in bytes[..5].iter().enumerate() {
                let pos = start + i;
                let bits = pos % 4 * 8;
                let word = &mut self.bias[pos / 4];
                *word = (*word & !(255 << bits)) | (u32::from(b) << bits);
            }
        }
        #[cfg(target_arch = "riscv32")]
        {
            self.bias[lane * 2] = bias as u32;
            self.bias[lane * 2 + 1] = (bias >> 32) as u32;
            self.shifts[lane * 2] = shift as i8;
        }
    }

    #[inline(always)]
    fn set_strip(&mut self, strip: &nomi::qgraph::ConvStrip<'_>, dest: &[i8], depthwise: bool) {
        self.rows = strip.rows as u32;
        self.tiles = if depthwise {
            strip.columns
        } else {
            strip.columns * (strip.input_channels / 16)
        } as u32;
        self.input_row_stride = strip.input_row_stride as u32;
        self.weight_row_stride = strip.weight_row_stride as u32;
        self.channels = strip.input_channels as u32;
        self.input_step = strip.input_pixel_stride as u32;
        self.output_gap = (strip.output_pixel_stride - 16) as u32;
        self.output_end = dest.as_ptr_range().end;
    }

    #[inline(always)]
    fn row_steps(strip: &nomi::qgraph::ConvStrip<'_>, grid: nomi::qgraph::StripRows) -> [usize; 3] {
        // Subtract the cursor advances of the inner pixel loop from
        // each row step in the target's native address arithmetic.
        [
            grid.count,
            grid.input_stride
                .wrapping_sub(strip.pixels.wrapping_mul(strip.input_pixel_stride)),
            grid.output_stride
                .wrapping_sub(strip.pixels.wrapping_mul(strip.output_pixel_stride)),
        ]
    }

    // Complete 3x3 windows with linear or ReLU activation. A partial
    // block guarantees 8-byte alignment and exactly 8 or 16 live lanes.
    #[inline(always)]
    unsafe fn depth3(
        &self,
        strip: &nomi::qgraph::ConvStrip<'_>,
        dest: &mut [i8],
        grid: nomi::qgraph::StripRows,
        partial: Option<usize>,
    ) {
        let kernel = match partial {
            Some(8) => nomi_depth3_partial8,
            Some(_) => nomi_depth3_partial16,
            None => nomi_depth3_strip16,
        };
        let steps = Self::row_steps(strip, grid);
        unsafe {
            kernel(
                self,
                strip.input.as_ptr(),
                strip.weights.as_ptr(),
                dest.as_mut_ptr(),
                strip.pixels,
                steps.as_ptr(),
            );
        }
    }

    // Single 8-byte aligned strip with the specified number of live lanes.
    #[inline(always)]
    unsafe fn partial_depth(
        &mut self,
        strip: &nomi::qgraph::ConvStrip<'_>,
        dest: &mut [i8],
        lanes: usize,
    ) {
        self.rows = strip.rows as u32;
        self.tiles = strip.columns as u32;
        self.input_row_stride = strip.input_row_stride as u32;
        self.weight_row_stride = strip.weight_row_stride as u32;
        self.input_step = strip.input_pixel_stride as u32;
        self.output_gap = (strip.output_pixel_stride - lanes) as u32;
        self.output_end = dest.as_ptr_range().end;
        // The 64-bit loads already advanced past the live lanes.
        self.channels = (strip.input_channels - lanes) as u32;
        let kernel = if lanes == 8 {
            nomi_depth_strip8
        } else {
            nomi_depth_strip16_unaligned
        };
        unsafe {
            kernel(
                self,
                strip.input.as_ptr(),
                strip.weights.as_ptr(),
                dest.as_mut_ptr(),
            )
        };
    }

    #[inline(always)]
    fn advance_depth_rows(&mut self) {
        // Every filter row, including the last, moves the activation
        // cursor down one row. Subtract those advances from the step to
        // the next window. The final tap of a row skips the gap.
        self.input_step = self
            .input_step
            .wrapping_sub(self.rows.wrapping_mul(self.input_row_stride));
        self.input_row_stride -= (self.tiles - 1) * self.channels;
        self.weight_row_stride -= (self.tiles - 1) * 16;
    }

    // The caller provides a checked, aligned 16-channel depthwise strip.
    #[inline(always)]
    unsafe fn depth_strip(&mut self, strip: &nomi::qgraph::ConvStrip<'_>, dest: &mut [i8]) {
        let (x, w, y) = (
            strip.input.as_ptr(),
            strip.weights.as_ptr(),
            dest.as_mut_ptr(),
        );
        if self.lookup.is_null() && (2..=7).contains(&strip.columns) {
            self.advance_depth_rows();
            unsafe { nomi_depth_rows16(self, x, w, y, strip.pixels) };
        } else {
            unsafe { nomi_depth_strip16(self, x, w, y) };
        }
    }

    // The caller sets strip geometry for a full aligned dense block and
    // proves that each accumulator fits, including all clipped prefixes.
    #[inline(always)]
    unsafe fn dense_strip(&mut self, strip: &nomi::qgraph::ConvStrip<'_>, dest: &mut [i8]) {
        unsafe {
            if strip.rows == 1 {
                nomi_point_strip16(
                    self,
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
                let consumed = (self.rows - 1) * self.input_row_stride + row_bytes;
                self.input_step = self.input_step.wrapping_sub(consumed);
                self.input_row_stride -= row_bytes;
                self.weight_row_stride -= row_bytes * 16;
                nomi_strip16(
                    self,
                    strip.input.as_ptr(),
                    strip.weights.as_ptr(),
                    dest.as_mut_ptr(),
                );
            }
        }
    }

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

    fn joined(block: &nomi::qgraph::JoinedBlock<'_>) -> Option<Self> {
        let params = Self::new(&block.channels, Some((block.range_cache, block.sources)));
        #[cfg(target_arch = "xtensa")]
        let params = params.or_else(|| {
            s3::joined_energy_bias(block).map(|bias| Self::with_bias(&block.channels, bias))
        });
        params
    }

    const RELU: u32 = 4;

    fn needs_software_lut(&self) -> bool {
        self.lookup.is_null() && self.column != Self::RELU
    }

    fn activation(lut: Option<Lookup<'_>>) -> (*const u8, u32) {
        // Columns 0..3 select a byte in a word bank. A null pointer with
        // column 4 requests signed vector max with zero on either ISA.
        if lut.is_some_and(Lookup::is_relu) {
            (core::ptr::null(), Self::RELU)
        } else {
            lut.and_then(native_lookup)
                .unwrap_or((core::ptr::null(), 0))
        }
    }

    fn with_bias(block: &nomi::qgraph::ChannelBlock<'_>, bias: [u32; 16]) -> Self {
        let (lookup, column) = Self::activation(block.lut);
        Self {
            bias,
            shifts: *block.shifts,
            lookup,
            column,
            ..Self::default()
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
