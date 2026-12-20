//! FP32 instructions for the ESP32-S3 and ESP32-P4 inference backends.
#![no_std]
#![cfg_attr(target_arch = "xtensa", feature(asm_experimental_arch))]

#[cfg(target_arch = "xtensa")]
pub mod division;
#[cfg(any(target_arch = "xtensa", all(feature = "p4", target_arch = "riscv32")))]
pub mod relu;
#[cfg(target_arch = "xtensa")]
pub mod softmax;

#[cfg(all(feature = "p4", target_arch = "riscv32"))]
core::arch::global_asm!(include_str!("project_p4.S"), fused = const cfg!(feature = "fma") as u8);

/// Dot two consecutive, 16-byte aligned BF16 rows with the same FP32 vector.
/// Each little-endian word holds two weights, low halfword first.
#[cfg(target_arch = "xtensa")]
pub fn bf16_pair(out: &mut [f32], x: &[f32], packed: &[u32]) {
    assert_eq!(out.len(), 2);
    assert!(!x.is_empty() && x.len().is_multiple_of(8));
    assert_eq!(packed.len(), x.len());
    assert_eq!(packed.as_ptr().align_offset(16), 0);
    unsafe extern "C" {
        fn nomi_bf16_pair(out: *mut f32, x: *const f32, packed: *const u32, groups: usize);
    }
    // Each iteration consumes 8 activations and 4 words from each row.
    // The two rows start on 16-byte boundaries. The kernel checks x
    // alignment separately and writes just the two final sums.
    unsafe {
        nomi_bf16_pair(out.as_mut_ptr(), x.as_ptr(), packed.as_ptr(), x.len() / 8);
    }
}

/// Write depth-64 dot products in [key, query] order, in groups of four
/// queries. S3 reads aligned CHW Q and K with the same plane stride. P4
/// reads Q packed as [group, depth, 4] and appends column maxima excluding
/// the last six keys, which may include padding.
#[cfg(any(target_arch = "xtensa", all(feature = "p4", target_arch = "riscv32")))]
pub fn scores64(scores: &mut [f32], k: &[f32], q: &[f32], pitch: usize, count: usize) {
    let stride = k.len() / 64;
    let groups = count.div_ceil(4);
    assert!(stride > 0 && stride * 64 == k.len());
    assert!(count > 0 && count <= pitch && pitch.is_multiple_of(4));
    #[cfg(target_arch = "xtensa")]
    {
        assert!(stride.is_multiple_of(4) && groups <= stride / 4);
        assert!(q.len() >= 63 * stride + groups * 4);
        assert_eq!((k.as_ptr().addr() | q.as_ptr().addr()) & 15, 0);
        assert_eq!(stride.checked_mul(pitch), Some(scores.len()));
    }
    #[cfg(target_arch = "riscv32")]
    {
        assert!(stride >= 6 && groups <= q.len() / (4 * 64));
        assert_eq!((stride + 1).checked_mul(pitch), Some(scores.len()));
    }
    unsafe extern "C" {
        fn nomi_qk64(
            scores: *mut f32,
            k: *const f32,
            q: *const f32,
            stride_bytes: usize,
            pitch_bytes: usize,
            groups: usize,
        );
    }
    // SAFETY: Each strip reads 64 complete rows of K and four lanes of Q
    // per group. The checked output includes all rounded lanes and, on
    // P4, the extra row. The two source slices cannot alias the destination.
    unsafe {
        nomi_qk64(
            scores.as_mut_ptr(),
            k.as_ptr(),
            q.as_ptr(),
            stride * 4,
            pitch * 4,
            groups,
        );
    }
}

/// Add one 3×3 CHW patch using filter rows in [input, tap, output]
/// order. The caller has checked that dropping zero inputs is exact.
/// Offsets outside a plane denote padding.
#[cfg(any(target_arch = "xtensa", all(feature = "p4", target_arch = "riscv32")))]
pub fn sparse64(
    out: &mut [f32],
    matrix: &[f32],
    source: &[f32],
    plane: usize,
    offsets: [usize; 9],
    scratch: &mut [f32],
) {
    assert_eq!(out.len(), 64);
    let channels = source.len() / plane;
    assert!(channels <= 64 && channels * plane == source.len());
    let terms = channels * 9;
    assert_eq!(matrix.len(), terms * 64);
    assert!(scratch.len() >= terms * 2);
    #[cfg(target_arch = "xtensa")]
    assert_eq!(
        (out.as_ptr().addr() | matrix.as_ptr().addr() | scratch.as_ptr().addr()) & 15,
        0
    );

    // Keep offsets as raw bits. The assembly reads them as byte offsets,
    // never as floats. Each nonzero term is reused for every output strip.
    let mut used = 0;
    let mut offset = 0;
    for input in source.chunks_exact(plane) {
        for index in offsets {
            let x = input.get(index).copied().unwrap_or_default();
            if x.to_bits() << 1 != 0 {
                scratch[used] = f32::from_bits(offset);
                scratch[used + 1] = x;
                used += 2;
            }
            offset += 64 * 4;
        }
    }
    if used == 0 {
        return;
    }
    unsafe extern "C" {
        fn nomi_sparse64(out: *mut f32, matrix: *const f32, entries: *const f32, terms: usize);
    }
    // SAFETY: The nonempty prefix contains only offsets we just wrote,
    // each identifying a complete 64-float row in matrix. The final odd
    // pair is loaded separately on S3. No input aliases the 64 outputs.
    unsafe {
        nomi_sparse64(
            out.as_mut_ptr(),
            matrix.as_ptr(),
            scratch.as_ptr(),
            used / 2,
        );
    }
}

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

/// Compute w*x - y with the same single rounding as the P4 multiply-add.
#[cfg(all(feature = "p4", target_arch = "riscv32"))]
#[inline(always)]
pub fn mul_sub(w: f32, x: f32, y: f32) -> f32 {
    let result: f32;
    // Only FP registers are touched.
    unsafe {
        core::arch::asm!("fmsub.s {result}, {w}, {x}, {y}",
            result = lateout(freg) result, w = in(freg) w, x = in(freg) x, y = in(freg) y,
            options(pure, nomem, nostack));
    }
    result
}

/// Correctly rounded single-precision square root for P4 normalization.
#[cfg(all(feature = "p4", target_arch = "riscv32"))]
#[inline(always)]
pub fn sqrtf(value: f32) -> f32 {
    let result: f32;
    // Both operands are FP registers. Select round-to-nearest-even explicitly.
    unsafe {
        core::arch::asm!("fsqrt.s {result}, {value}, rne",
            result = lateout(freg) result, value = in(freg) value,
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

/// Truncate toward zero, saturating to the unsigned range. On RV32F
/// both NaN and positive overflow produce u32::MAX.
#[cfg(all(feature = "p4", target_arch = "riscv32"))]
#[inline(always)]
pub fn trunc_unsigned(value: f32) -> u32 {
    let result: u32;
    unsafe {
        core::arch::asm!("fcvt.wu.s {result}, {value}, rtz",
            result = lateout(reg) result, value = in(freg) value,
            options(pure, nomem, nostack));
    }
    result
}

/// Convert a signed accumulator with one final RNE conversion on RV32F.
/// Select the first multiple of six that makes the value fit i32.
/// The previous shift would leave at least 32 significant bit positions,
/// so at least 26 remain. All shifts are constant on RV32.
/// The low bit is sticky, strictly below the 24-bit significand and its
/// rounding bit. This preserves both sides of every tie, including for
/// negative values. Multiplication by a power of two is exact here.
#[cfg(any(test, all(feature = "p4", target_arch = "riscv32")))]
#[inline(always)]
pub fn accumulator_f32(x: i64) -> f32 {
    #[inline(always)]
    fn scaled<const N: u32>(x: i64) -> f32 {
        let sticky = i32::from(x & ((1i64 << N) - 1) != 0);
        ((x >> N) as i32 | sticky) as f32 * (1u64 << N) as f32
    }
    if i64::from(x as i32) == x {
        return x as i32 as f32;
    }
    let high = (x >> 32) as i32;
    // Mask out sign extension. A shift by N is sufficient when fewer
    // than N bits of the high word differ from the sign.
    match high ^ (high >> 31) {
        0..=31 => scaled::<6>(x),
        32..=2047 => scaled::<12>(x),
        2048..=131071 => scaled::<18>(x),
        131072..=8388607 => scaled::<24>(x),
        8388608..=536870911 => scaled::<30>(x),
        _ => scaled::<36>(x),
    }
}

#[cfg(test)]
#[test]
fn accumulator_rounds_once() {
    let check = |x: i64| assert_eq!(accumulator_f32(x).to_bits(), (x as f32).to_bits(), "{x}");
    check(i64::MIN);
    check(i64::MAX);
    check(0);
    for shift in [0, 6, 12, 18, 24, 30] {
        for d in -3..=3 {
            let edge = 1i64 << (31 + shift);
            check(edge + d);
            check(-edge + d);
        }
    }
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

#[cfg(any(target_arch = "xtensa", all(feature = "p4", target_arch = "riscv32")))]
mod spatial;
#[cfg(any(target_arch = "xtensa", all(feature = "p4", target_arch = "riscv32")))]
pub use spatial::Spatial3;

#[cfg(any(target_arch = "xtensa", all(feature = "p4", target_arch = "riscv32")))]
/// Add two products per table. Buffers are feature-major and scores
/// are initialized by the caller. A special value forces exact refinement.
pub fn half_prefix_sums4(sums: &mut [[f32; 4]], codes: &[u8], pairs: &[[[f32; 4]; 256]]) -> bool {
    if sums.is_empty()
        || pairs.is_empty()
        || sums
            .len()
            .checked_mul(pairs.len())
            .and_then(|n| n.checked_mul(2))
            != Some(codes.len())
        || (sums.as_ptr().addr() | pairs.as_ptr().addr()) & 15 != 0
    {
        return false;
    }
    unsafe extern "C" {
        fn nomi_add_pair_prefixes(
            dst: *mut f32,
            products: *const f32,
            codes: *const u8,
            rows: usize,
            pairs: usize,
        );
    }
    // Every input pair is a complete table. Out-of-range bytes skip both
    // loads. The remaining offsets are in 0..64 and 128..192, plus an
    // extra 64 for the second column. Scores cannot alias the tables.
    unsafe {
        nomi_add_pair_prefixes(
            sums.as_mut_ptr().cast(),
            pairs.as_ptr().cast(),
            codes.as_ptr(),
            sums.len(),
            pairs.len(),
        )
    }
    true
}

#[cfg(any(target_arch = "xtensa", all(feature = "p4", target_arch = "riscv32")))]
/// Add packed lookup products into four lanes per row. Return false
/// before any writes for layouts that need the scalar implementation.
pub fn interval_sums4(sums: &mut [[f32; 4]], codes: &[u8], products: &[[[f32; 4]; 256]]) -> bool {
    interval_sums(sums, codes, products)
}

#[cfg(any(target_arch = "xtensa", all(feature = "p4", target_arch = "riscv32")))]
/// Add packed lookup products into four or eight lanes per row. Return false
/// before any writes for layouts that need the scalar implementation.
pub fn interval_sums<const N: usize>(
    sums: &mut [[f32; N]],
    codes: &[u8],
    products: &[[[f32; N]; 256]],
) -> bool {
    if sums.is_empty()
        || !sums.len().is_multiple_of(4)
        || products.is_empty()
        || sums
            .len()
            .checked_mul(products.len())
            .and_then(|n| n.checked_mul(3))
            != Some(codes.len())
        || codes.as_ptr().addr() & 3 != 0
        || (sums.as_ptr().addr() | products.as_ptr().addr()) & 15 != 0
    {
        return false;
    }
    unsafe extern "C" {
        fn nomi_interval_groups(
            sums: *mut f32,
            products: *const f32,
            codes: *const u8,
            quads: usize,
            groups: usize,
        );
        fn nomi_interval_groups8(
            sums: *mut f32,
            products: *const f32,
            codes: *const u8,
            quads: usize,
            groups: usize,
        );
    }
    let accumulate = match N {
        4 => nomi_interval_groups,
        8 => nomi_interval_groups8,
        _ => return false,
    };
    // SAFETY: The kernel width matches N. Each iteration reads three
    // aligned words and updates four disjoint, aligned rows. All indices
    // are masked to six bits. The length check covers the final load.
    unsafe {
        accumulate(
            sums.as_mut_ptr().cast(),
            products.as_ptr().cast(),
            codes.as_ptr(),
            sums.len() / 4,
            products.len(),
        );
    }
    true
}
