//! Ordered FP32 kernels for ESP32-S3. The caller selects this backend at build time.
#![no_std]
#![cfg(target_arch = "xtensa")]

/// Accumulate one ordered CHW projection. The source may start partway
/// through the first plane when two cores share an output channel.
pub fn project(out: &mut [f32], weights: &[f32], src: &[f32], stride: usize) -> bool {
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
    }
    // Every eight-pixel load and store is aligned and in its respective slice.
    unsafe {
        nomi_project8(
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
