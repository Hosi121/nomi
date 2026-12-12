//! FP32 instructions for the ESP32-S3 and ESP32-P4 inference backends.
#![no_std]
#![cfg_attr(
    all(feature = "fma", target_arch = "xtensa"),
    feature(asm_experimental_arch)
)]

#[cfg(all(feature = "p4", target_arch = "riscv32"))]
core::arch::global_asm!(include_str!("project_p4.S"), fused = const cfg!(feature = "fma") as u8);

/// Accumulate the full six-position strips of four adjacent CHW output rows.
/// Returns the number of positions written in each plane.
#[cfg(all(feature = "p4", target_arch = "riscv32"))]
pub fn project_four(
    out: &mut [f32],
    src: &[f32],
    weights: &[f32],
    positions: usize,
    row_stride: usize,
) -> usize {
    if positions < 6 || !src.len().is_multiple_of(positions) {
        return 0;
    }
    let channels = src.len() / positions;
    if channels == 0
        || row_stride < channels
        || positions.checked_mul(4) != Some(out.len())
        || weights
            .len()
            .checked_sub(channels)
            .is_none_or(|remaining| row_stride > remaining / 3)
    {
        return 0;
    }
    unsafe extern "C" {
        fn nomi_fp32_project4x6(
            out: *mut f32,
            src: *const f32,
            weights: *const f32,
            channels: usize,
            stride_bytes: usize,
            strips: usize,
            row_stride_bytes: usize,
        );
    }
    let strips = positions / 6;
    // Each strip reads six floats per input plane and accumulates into the
    // corresponding six floats of all four output planes. Slices do not alias.
    unsafe {
        nomi_fp32_project4x6(
            out.as_mut_ptr(),
            src.as_ptr(),
            weights.as_ptr(),
            channels,
            positions * 4,
            strips,
            row_stride * 4,
        );
    }
    strips * 6
}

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
#[cfg(any(
    all(feature = "fma", target_arch = "xtensa"),
    all(any(feature = "fma", feature = "p4"), target_arch = "riscv32")
))]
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

/// Round once to the nearest signed word, with ties to even. RV32F
/// saturates overflows, but would map NaN to the largest positive integer.
#[cfg(all(feature = "p4", target_arch = "riscv32"))]
#[inline(always)]
pub fn nearest_i32(value: f32) -> i32 {
    if value.is_nan() {
        return 0;
    }
    let result: i32;
    // RNE is explicit and does not depend on the caller's rounding mode.
    unsafe {
        core::arch::asm!("fcvt.w.s {result}, {value}, rne",
            result = lateout(reg) result, value = in(freg) value,
            options(pure, nomem, nostack));
    }
    result
}

/// Convert a signed accumulator with one final RNE conversion on RV32F.
/// Discard at most six bits per step. When a value no longer fits i32,
/// it has at least 32 significant bit positions, so at least 26 remain.
/// The low bit is sticky, strictly below the 24-bit significand and its
/// rounding bit. This preserves both sides of every tie, including for
/// negative values. Multiplication by a power of two is exact here.
#[cfg(any(test, all(feature = "p4", target_arch = "riscv32")))]
#[inline(always)]
pub fn accumulator_f32(mut x: i64) -> f32 {
    let mut scale = 1.0;
    while i64::from(x as i32) != x {
        x = (x >> 6) | i64::from(x & 63 != 0);
        scale *= 64.0;
    }
    (x as i32 as f32) * scale
}

#[cfg(test)]
#[test]
fn accumulator_rounds_once() {
    let check = |x: i64| assert_eq!(accumulator_f32(x).to_bits(), (x as f32).to_bits(), "{x}");
    check(i64::MIN);
    check(i64::MAX);
    check(0);
    for exponent in 23..63 {
        let base = 1i64 << exponent;
        let ulp = base >> 23;
        for half in 0..=4 {
            for d in -2..=2 {
                let x = base + half * ulp / 2 + d;
                check(x);
                check(-x);
            }
        }
    }
    let mut state = 1u64;
    for _ in 0..100000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        check((state as i64) >> (state & 31));
    }
}
