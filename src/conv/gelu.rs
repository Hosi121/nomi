//! Use a conservative integer bound to find exact GELU zeros.
//! The integer result is never used as a replacement for an FP32 value.
use super::{
    POINTWISE_FMA, PlaneExecutor,
    relu::{kernel, magnitude, power},
};

const WIDTH: usize = 384;
const LANES: usize = 8;
const STRIP: usize = WIDTH * LANES;

#[repr(align(16))]
struct Row([i16; WIDTH]);

fn gelu(x: f32) -> f32 {
    x * 0.5 * (1. + crate::erf(x * core::f32::consts::FRAC_1_SQRT_2))
}

// Truncate x and w scaled by 2^(14-ex) and 2^(14-ew), respectively.
// In units U = 2^(ex+ew-28), each magnitude is < 2^15. Each truncated
// product differs from the exact product by < 2^16 U. Every integer
// prefix fits a signed 40-bit accumulator, since 384 * 2^30 < 2^39.
//
// U >= 2^-33 and |bias| <= 32 give a scaled bias <= 2^38. Rounded
// products have magnitude <= 2^30 U and error <= 64 U, even with
// subnormal flushing. Thus the first 192 partial sums stay below
// 2^39 U in magnitude, and all 384 stay below 2^40 U (including
// rounding). Charge a full ulp per add: 2^15 then 2^16 units.
// 384 * (2^16 + 64) + 192 * (2^15 + 2^16) < 3 * 2^24.
// One more unit of 2^24 U covers the shifted dot's discarded bits.
// The final upper bound uses one rounded addition. Monotonic rounding
// makes the strict comparison conservative. At and below -5.66 the
// scaled erf argument is below -4 and GELU produces negative zero.
#[inline]
fn zero(peak: i32, unit: f32, bias: f32) -> bool {
    bias + (peak + 4) as f32 * unit < -5.66
}

/// Project CHW positions from 384 channels through [outputs, 384] weights
/// and the ordered erf-based GELU. This is useful for sparse feed-forward
/// layers. Each consecutive group of eight positions is tested together.
///
/// Provide 192 * positions + 3 FP32 scratch elements. On S3 align input and
/// output to 16 bytes. Returns false with output untouched for unsupported
/// shapes, insufficient scratch, input magnitudes >= 2^16 or fused kernels.
pub fn project_gelu384(
    input: &[f32],
    weights: &[f32],
    biases: &[f32],
    output: &mut [f32],
    scratch: &mut [f32],
    executor: &dyn PlaneExecutor,
) -> bool {
    let positions = input.len() / WIDTH;
    if POINTWISE_FMA
        || positions == 0
        || !positions.is_multiple_of(LANES)
        || positions * WIDTH != input.len()
        || biases.is_empty()
        || biases.len().checked_mul(WIDTH) != Some(weights.len())
        || biases.len().checked_mul(positions) != Some(output.len())
        || (cfg!(target_arch = "xtensa")
            && (input.as_ptr().addr() | output.as_ptr().addr()) & 15 != 0)
    {
        return false;
    }
    let ex = (magnitude(input) >> 23) as i32 - 127;
    if ex > 15 {
        return false;
    }
    let ex = ex.max(0);
    let skip = scratch.as_ptr().align_offset(16);
    let Some(raw) = scratch
        .get_mut(skip..)
        .and_then(|s| s.get_mut(..input.len() / 2))
    else {
        return false;
    };
    let packed = bytemuck::cast_slice_mut::<f32, i16>(raw);
    for (i, tile) in packed.chunks_exact_mut(STRIP).enumerate() {
        kernel::pack8(tile, &input[i * LANES..], positions, power(14 - ex));
    }
    executor.for_each(
        output,
        positions,
        positions * WIDTH,
        &mut || {},
        &|row, plane| {
            let bias = biases[row];
            let w = &weights[row * WIDTH..][..WIDTH];
            let ew = ((magnitude(w) >> 23) as i32 - 127).max(-5);
            let valid = ew <= 15 && bias.abs() <= 32.;
            let mut q = Row([0; WIDTH]);
            if valid {
                let scale = power(14 - ew);
                for (dst, &v) in q.0.iter_mut().zip(w) {
                    *dst = kernel::truncate(v * scale);
                }
            }
            let unit = power(ex + ew.min(15) - 4);
            for (j, (tile, out)) in packed
                .chunks_exact(STRIP)
                .zip(plane.chunks_exact_mut(LANES))
                .enumerate()
            {
                if valid && zero(kernel::screen8(tile, &q.0, 24), unit, bias) {
                    out.fill(-0.);
                } else {
                    kernel::project8(out, &input[j * LANES..], w, positions, bias);
                    for v in out {
                        *v = gelu(*v);
                    }
                }
            }
        },
    );
    true
}
