//! Scalar operations on the ESP32-S3 softmax path.
use core::arch::asm;

/// Return the first maximum of a row, ignoring NaNs.
pub fn maximum(values: &[f32]) -> f32 {
    unsafe extern "C" {
        fn nomi_score_max(ptr: *const f32, len: usize, init: u32) -> u32;
    }
    // SAFETY: The loop reads one FP32 per element. An empty row or one
    // containing only NaNs and negative infinities leaves -Inf unchanged.
    let bits =
        unsafe { nomi_score_max(values.as_ptr(), values.len(), f32::NEG_INFINITY.to_bits()) };
    f32::from_bits(bits)
}

/// Truncate the bounded power of two in the softmax exponential.
#[inline(always)]
pub fn exp_shift(x: f32) -> i32 {
    let value = core::f32::consts::LOG2_E * x - 0.5;
    let k;
    // SAFETY: This operation uses only FP and integer registers. In the
    // reduced branch -80 <= x < -1, so truncation cannot overflow.
    unsafe {
        asm!("trunc.s {k}, {value}, 0", k = out(reg) k, value = in(freg) value,
             options(pure, nomem, nostack));
    }
    k
}

/// Replace the leading scaled differences in [-32, 0] with the same
/// FP32 exponentials as libm. Return the processed count and ordered sum.
/// Each written weight is between exp(-32) and 1.
pub fn prefix(row: &mut [f32], scale: f32, max: f32) -> (usize, f32) {
    unsafe extern "C" {
        fn nomi_exp_prefix(
            ptr: *mut f32,
            count: usize,
            scale: u32,
            max: u32,
            sum: *mut f32,
            constants: *const u32,
        ) -> usize;
    }
    // log2(e), -1/2, -ln2_hi, ln2_lo, libm P1 and P2, -32, and the
    // first negative float beyond the small-argument branch of expf.
    static C: [u32; 8] = [
        core::f32::consts::LOG2_E.to_bits(),
        (-0.5f32).to_bits(),
        0xbf31_7200,
        0x35bf_be8e,
        0x3e2a_aa8f,
        0xbb35_5215,
        0xc200_0000,
        0xb900_0001,
    ];
    let mut sum = 0.;
    // SAFETY: The loop reads at most row.len() elements, stores only
    // after reading each one, and writes one sum. C has eight entries.
    let count = unsafe {
        nomi_exp_prefix(
            row.as_mut_ptr(),
            row.len(),
            scale.to_bits(),
            max.to_bits(),
            &mut sum,
            C.as_ptr(),
        )
    };
    (count, sum)
}

/// Divide a complete prefix by its sum in [1, 2^24]. The two corrections
/// use the residual of the rounded product. The first gives a faithful
/// quotient and the second rounds it correctly (Markstein's theorem).
/// With weights >= exp(-32) > 2^-47, even the lowest possible bit of
/// a nonzero residual is normal (2^(-47 - 24 - 2*23) = 2^-117).
pub fn divide_bounded(row: &mut [f32], sum: f32) {
    debug_assert!((1.0..=16_777_216.0).contains(&sum));
    let y = 1. / sum;
    let p = row.as_mut_ptr();
    // SAFETY: The pointers advance by one FP32 per iteration over the
    // same exclusive slice. Each numerator is read before being replaced.
    unsafe {
        asm!("loopnez {count}, 2f",
            "lsip {a}, {src}, 4",
            "mul.s {q}, {a}, {y}",
            "mov.s {r}, {a}",
            "madd.s {r}, {neg}, {q}",
            "madd.s {q}, {r}, {y}",
            "madd.s {a}, {neg}, {q}",
            "madd.s {q}, {a}, {y}",
            "ssip {q}, {dst}, 4",
            "2:", count=in(reg) row.len(), src=inout(reg) p=>_,dst=inout(reg) p=>_,
            a=out(freg) _,q=out(freg) _,r=out(freg) _,y=in(freg)y,neg=in(freg) -sum,options(nostack));
    }
}
