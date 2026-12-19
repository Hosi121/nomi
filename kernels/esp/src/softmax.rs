//! ESP32-S3 softmax over a contiguous row or one column of a score tile.
use core::arch::asm;

fn stride_bytes(step: usize) -> usize {
    assert!((1..=isize::MAX as usize / 4).contains(&step));
    step * 4
}

/// Return the first maximum of a row, ignoring NaNs.
pub fn maximum(values: &[f32]) -> f32 {
    maximum_strided(values, 1)
}

/// As in `maximum`, visiting elements 0, step, 2*step, ... of the slice.
pub fn maximum_strided(values: &[f32], step: usize) -> f32 {
    unsafe extern "C" {
        fn nomi_score_max(ptr: *const f32, len: usize, init: u32, stride: usize) -> u32;
    }
    let stride = stride_bytes(step);
    // SAFETY: The last visited index is strictly below values.len().
    // An empty slice, only NaNs or negative infinities leave -Inf unchanged.
    let bits = unsafe {
        nomi_score_max(
            values.as_ptr(),
            values.len().div_ceil(step),
            f32::NEG_INFINITY.to_bits(),
            stride,
        )
    };
    f32::from_bits(bits)
}

/// Truncate the bounded power of two in the softmax exponential.
#[inline(always)]
pub fn exp_shift(x: f32) -> i32 {
    let value = core::f32::consts::LOG2_E * x - 0.5;
    let k;
    // SAFETY: This operation uses only FP and integer registers. In the
    // reduced branch -80 <= x < -2^-13, so truncation cannot overflow.
    unsafe {
        asm!("trunc.s {k}, {value}, 0", k = out(reg) k, value = in(freg) value,
             options(pure, nomem, nostack));
    }
    k
}

/// Replace the leading scaled differences in [-54, 0] with the same
/// FP32 exponentials as libm. Return the processed count and ordered sum.
/// Each written weight is between exp(-54) and 1.
pub fn prefix(row: &mut [f32], scale: f32, max: f32) -> (usize, f32) {
    prefix_strided(row, 1, scale, max)
}

/// Visit one column in key order. The returned count is in keys.
pub fn prefix_strided(row: &mut [f32], step: usize, scale: f32, max: f32) -> (usize, f32) {
    #[repr(C)]
    struct Column {
        sum: f32,
        stride: usize,
    }
    unsafe extern "C" {
        fn nomi_exp_prefix(
            ptr: *mut f32,
            count: usize,
            scale: u32,
            max: u32,
            column: *mut Column,
            constants: *const u32,
        ) -> usize;
    }
    // log2(e), -1/2, -ln2_hi, ln2_lo, libm P1 and P2, -54, and the
    // first negative float beyond the small-argument branch of expf.
    static C: [u32; 8] = [
        core::f32::consts::LOG2_E.to_bits(),
        (-0.5f32).to_bits(),
        0xbf31_7200,
        0x35bf_be8e,
        0x3e2a_aa8f,
        0xbb35_5215,
        (-54f32).to_bits(),
        0xb900_0001,
    ];
    let mut column = Column {
        sum: 0.,
        stride: stride_bytes(step),
    };
    // SAFETY: Every visited index is a multiple of step below row.len().
    // The loop reads the stride and writes the sum. C has eight entries.
    let count = unsafe {
        nomi_exp_prefix(
            row.as_mut_ptr(),
            row.len().div_ceil(step),
            scale.to_bits(),
            max.to_bits(),
            &mut column,
            C.as_ptr(),
        )
    };
    (count, column.sum)
}

/// Divide a complete prefix by its sum in [1, 2^24]. The two corrections
/// use the residual of the rounded product. The first gives a faithful
/// quotient and the second rounds it correctly (Markstein's theorem).
/// For b = sum in [2^e, 2^(e+1)), both the reciprocal and its
/// rounding are at least 2^(-e-1). With a >= exp(-54) > 2^-78,
/// the first quotient is at least 2^(-79-e). Its correction is
/// faithful to a/b, which has the same lower bound. Multiplying
/// either quotient by b gives an exact multiple of 2^(-79-e-23)
/// times 2^(e-23). Thus even the smallest nonzero fused residual
/// a - b*q is at least 2^-125 in magnitude, still normal.
pub fn divide_bounded(row: &mut [f32], sum: f32) {
    divide_bounded_strided(row, 1, sum)
}

/// Normalize the same column visited by `prefix_strided` after a full prefix.
pub fn divide_bounded_strided(row: &mut [f32], step: usize, sum: f32) {
    debug_assert!((1.0..=16_777_216.0).contains(&sum));
    let y = 1. / sum;
    let p = row.as_mut_ptr();
    let stride = stride_bytes(step);
    // SAFETY: Both pointers visit exactly the elements of row.step_by(step).
    // Each numerator is read before being replaced.
    unsafe {
        asm!("loopnez {count}, 2f",
            "lsxp {a}, {src}, {stride}",
            "mul.s {q}, {a}, {y}",
            "mov.s {r}, {a}",
            "madd.s {r}, {neg}, {q}",
            "madd.s {q}, {r}, {y}",
            "madd.s {a}, {neg}, {q}",
            "madd.s {q}, {a}, {y}",
            "ssxp {q}, {dst}, {stride}",
            "2:", count=in(reg) row.len().div_ceil(step), stride=in(reg) stride, src=inout(reg) p=>_,dst=inout(reg) p=>_,
            a=out(freg) _,q=out(freg) _,r=out(freg) _,y=in(freg)y,neg=in(freg) -sum,options(nostack));
    }
}
