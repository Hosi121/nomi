//! FP32 instructions for the ESP32-S3 and ESP32-P4 inference backends.
#![no_std]
#![cfg_attr(
    all(feature = "fma", target_arch = "xtensa"),
    feature(asm_experimental_arch)
)]

/// Accumulate one CHW projection in channel order. The caller selects the
/// rounding policy and may pass a subrange when two cores share a plane.
#[cfg(target_arch = "xtensa")]
pub fn project<const FUSED: bool>(
    out: &mut [f32],
    weights: &[f32],
    src: &[f32],
    stride: usize,
) -> bool {
    if out.is_empty()
        || !out.len().is_multiple_of(8)
        || stride < out.len()
        || !stride.is_multiple_of(4)
        || weights.is_empty()
        || !src.as_ptr().addr().is_multiple_of(16)
        || !out.as_ptr().addr().is_multiple_of(16)
        || src
            .len()
            .checked_sub(out.len())
            .is_none_or(|rest| (weights.len() - 1) > rest / stride)
    {
        return false;
    }
    let Some(bytes) = stride.checked_mul(4) else {
        return false;
    };
    unsafe extern "C" {
        fn nomi_project8(
            out: *mut f32,
            src: *const f32,
            weights: *const f32,
            channels: usize,
            stride: usize,
            strips: usize,
        );
        fn nomi_project8_fma(
            out: *mut f32,
            src: *const f32,
            weights: *const f32,
            channels: usize,
            stride: usize,
            strips: usize,
        );
    }
    let kernel = if FUSED {
        nomi_project8_fma
    } else {
        nomi_project8
    };
    // Every eight-pixel load and store is aligned and in its respective slice.
    unsafe {
        kernel(
            out.as_mut_ptr(),
            src.as_ptr(),
            weights.as_ptr(),
            weights.len(),
            bytes,
            out.len() / 8,
        )
    };
    true
}

/// One FP32 rounding in the current floating-point environment.
#[cfg(all(feature = "fma", any(target_arch = "xtensa", target_arch = "riscv32")))]
#[inline(always)]
pub fn mul_add(w: f32, x: f32, sum: f32) -> f32 {
    let result: f32;
    // Only FP registers are touched. These targets have a scalar FPU.
    unsafe {
        #[cfg(target_arch = "riscv32")]
        core::arch::asm!("fmadd.s {result}, {w}, {x}, {sum}",
            result = lateout(freg) result, w = in(freg) w, x = in(freg) x, sum = in(freg) sum,
            options(pure, nomem, nostack));
        #[cfg(target_arch = "xtensa")]
        core::arch::asm!("madd.s {acc}, {w}, {x}",
            acc = inout(freg) sum => result, w = in(freg) w, x = in(freg) x,
            options(pure, nomem, nostack));
    }
    result
}
