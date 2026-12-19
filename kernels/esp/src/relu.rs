//! Eight adjacent FP32 results with a shared integer upper-bound test.

fn check_patch(src: &[f32], stride: usize, taps: usize) {
    assert!(matches!(taps, 288 | 384));
    assert!(stride >= 8 && stride <= src.len().saturating_sub(8) / (taps - 1));
    #[cfg(target_arch = "xtensa")]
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
    let taps = dst.len() / 8;
    assert_eq!(dst.len(), taps * 8);
    check_patch(src, stride, taps);
    unsafe extern "C" {
        fn nomi_pack8(dst: *mut i16, x: *const f32, step: usize, scale: u32, taps: usize);
    }
    // Each row has eight aligned inputs and exactly eight output halfwords.
    unsafe {
        nomi_pack8(
            dst.as_mut_ptr(),
            src.as_ptr(),
            stride * 4,
            scale.to_bits(),
            taps,
        )
    }
}

/// Return the largest of eight QACC lanes after a signed shift.
/// The sign test selects a shift that keeps each result within i16.
#[inline(always)]
pub fn screen8(x: &[i16], w: &[i16], shift: u32) -> i32 {
    assert!((8..=24).contains(&shift));
    assert!(matches!(w.len(), 288 | 384));
    assert_eq!(x.len(), 8 * w.len());
    assert_eq!((x.as_ptr().addr() | w.as_ptr().addr()) & 15, 0);
    unsafe extern "C" {
        fn nomi_screen8(x: *const i16, w: *const i16, shift: u32, rest: usize) -> i32;
    }
    // 36 or 48 aligned groups. The final pair of MACs does not preload another group.
    unsafe { nomi_screen8(x.as_ptr(), w.as_ptr(), shift, w.len() / 8 - 1) }
}

/// Evaluate all eight FP32 results for a strip whose sign is uncertain.
#[inline]
pub fn project8(dst: &mut [f32], src: &[f32], w: &[f32], stride: usize, bias: f32) {
    assert_eq!(dst.len(), 8);
    assert!(matches!(w.len(), 288 | 384));
    #[cfg(target_arch = "xtensa")]
    {
        dst.fill(bias);
        assert!(super::project::<false>(dst, w, src, stride));
    }
    #[cfg(target_arch = "riscv32")]
    {
        check_patch(src, stride, w.len());
        unsafe extern "C" {
            fn nomi_active8(
                dst: *mut f32,
                src: *const f32,
                w: *const f32,
                step: usize,
                bias: u32,
                groups: usize,
            );
        }
        // 72 or 96 groups of four rows, no preload, eight final scalar stores.
        unsafe {
            nomi_active8(
                dst.as_mut_ptr(),
                src.as_ptr(),
                w.as_ptr(),
                stride * 4,
                bias.to_bits(),
                w.len() / 4,
            )
        }
    }
}
