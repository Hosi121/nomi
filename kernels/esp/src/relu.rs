//! Eight adjacent 32-channel 3×3 projections with a shared sign test.

const TAPS: usize = 288;

fn check_patch(src: &[f32], stride: usize) {
    assert!(stride >= 8 && stride <= src.len().saturating_sub(8) / (TAPS - 1));
    assert!(stride.is_multiple_of(4) && src.as_ptr().addr().is_multiple_of(16));
}

/// Truncate a finite scaled coefficient in (-32768, 32768) toward zero.
#[inline(always)]
pub fn truncate(x: f32) -> i16 {
    let y: i32;
    // All inputs are in range in the sign test. The instruction returns
    // an integer even outside that range, with ISA-specific saturation.
    unsafe {
        #[cfg(target_arch = "xtensa")]
        core::arch::asm!("trunc.s {y}, {x}, 0", x=in(freg)x,y=lateout(reg)y,options(nomem,nostack,pure));
        #[cfg(target_arch = "riscv32")]
        core::arch::asm!("fcvt.w.s {y}, {x}, rtz", x=in(freg)x,y=lateout(reg)y,options(nomem,nostack,pure));
    }
    y as i16
}

/// Scale and truncate the first eight columns of each row.
#[inline]
pub fn pack8(dst: &mut [i16], src: &[f32], stride: usize, scale: f32) {
    assert_eq!(dst.len(), 8 * TAPS);
    check_patch(src, stride);
    unsafe extern "C" {
        fn nomi_pack8(dst: *mut i16, x: *const f32, step: usize, scale: u32);
    }
    // Each row has eight aligned inputs and exactly eight output halfwords.
    unsafe { nomi_pack8(dst.as_mut_ptr(), src.as_ptr(), stride * 4, scale.to_bits()) }
}

/// Return the largest of eight QACC lanes after a signed shift.
/// The sign test selects a shift that keeps each result within i16.
#[inline(always)]
pub fn screen8(x: &[i16], w: &[i16], shift: u32) -> i32 {
    assert!((8..=24).contains(&shift));
    assert_eq!(x.len(), 8 * TAPS);
    assert_eq!(w.len(), TAPS);
    assert_eq!((x.as_ptr().addr() | w.as_ptr().addr()) & 15, 0);
    unsafe extern "C" {
        fn nomi_screen8(x: *const i16, w: *const i16, shift: u32) -> i32;
    }
    // 36 aligned groups. The final pair of MACs does not preload another group.
    unsafe { nomi_screen8(x.as_ptr(), w.as_ptr(), shift) }
}

/// Evaluate all eight FP32 results for a strip whose sign is uncertain.
#[inline]
pub fn project8(dst: &mut [f32], src: &[f32], w: &[f32], stride: usize, bias: f32) {
    assert_eq!(dst.len(), 8);
    assert_eq!(w.len(), TAPS);
    #[cfg(target_arch = "xtensa")]
    {
        dst.fill(bias);
        assert!(super::project::<false>(dst, w, src, stride));
    }
    #[cfg(target_arch = "riscv32")]
    {
        check_patch(src, stride);
        unsafe extern "C" {
            fn nomi_active8(dst: *mut f32, src: *const f32, w: *const f32, step: usize, bias: u32);
        }
        // 72 groups of four rows, no preload, eight final scalar stores.
        unsafe {
            nomi_active8(
                dst.as_mut_ptr(),
                src.as_ptr(),
                w.as_ptr(),
                stride * 4,
                bias.to_bits(),
            )
        }
    }
}
