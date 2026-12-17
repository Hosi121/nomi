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
