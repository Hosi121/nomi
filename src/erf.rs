//! Ordered FP32 error function for GELU activations.
//! Based on libm 0.2.16 erff. Keep the exact polynomial evaluation order
//! and share the exponential reduction used for attention.

/* origin: FreeBSD /usr/src/lib/msun/src/s_erff.c */
/*
 * Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
 */
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

use crate::attention::softmax_exp;

#[inline(always)]
fn ratio(a: f32, b: f32) -> f32 {
    #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
    {
        nomi_esp_kernels::division::quotient(a, b)
    }
    #[cfg(not(all(feature = "esp32s3-fp", target_arch = "xtensa")))]
    {
        a / b
    }
}

/// Evaluate erf with the same FP32 rounding as libm 0.2.16. Tiny inputs,
/// large tails and exceptional values take the ordinary libm path.
#[inline(always)]
pub fn erf(x: f32) -> f32 {
    let bits = x.to_bits() & 0x7fff_ffff;
    // erff rounds to ±1 from |x| = 4 to infinity. The entire interval
    // [4, 6) is checked in release. Above that libm returns ±(1-2^-120).
    if (0x4080_0000..=0x7f80_0000).contains(&bits) {
        return 1.0_f32.copysign(x);
    }
    if !(0x3180_0000..0x4036_db6d).contains(&bits) {
        return libm::erff(x);
    }
    if bits < 0x3f58_0000 {
        // 2^-28 <= |x| < 0.84375
        const PP0: f32 = f32::from_bits(0x3e03_75d4);
        const PP1: f32 = f32::from_bits(0xbea6_6beb);
        const PP2: f32 = f32::from_bits(0xbce9_528f);
        const PP3: f32 = f32::from_bits(0xbbbd_1489);
        const PP4: f32 = f32::from_bits(0xb7c7_56b1);
        const QQ1: f32 = f32::from_bits(0x3ecb_bbce);
        const QQ2: f32 = f32::from_bits(0x3d85_2a63);
        const QQ3: f32 = f32::from_bits(0x3ba6_8116);
        const QQ4: f32 = f32::from_bits(0x390a_ee49);
        const QQ5: f32 = f32::from_bits(0xb684_e21a);

        let z = x * x;
        let r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        let s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        return x + x * ratio(r, s);
    }
    let a = f32::from_bits(bits);
    let complement = if bits < 0x3fa0_0000 {
        // 0.84375 <= |x| < 1.25
        const ERX: f32 = f32::from_bits(0x3f58_560b);
        const PA0: f32 = f32::from_bits(0xbb1a_cdc6);
        const PA1: f32 = f32::from_bits(0x3ed4_6805);
        const PA2: f32 = f32::from_bits(0xbebe_9208);
        const PA3: f32 = f32::from_bits(0x3ea2_fe54);
        const PA4: f32 = f32::from_bits(0xbde3_1cc2);
        const PA5: f32 = f32::from_bits(0x3d11_51b3);
        const PA6: f32 = f32::from_bits(0xbb0d_f9c0);
        const QA1: f32 = f32::from_bits(0x3dd9_f331);
        const QA2: f32 = f32::from_bits(0x3f0a_5785);
        const QA3: f32 = f32::from_bits(0x3d93_1ae7);
        const QA4: f32 = f32::from_bits(0x3e01_3307);
        const QA5: f32 = f32::from_bits(0x3c5f_6e13);
        const QA6: f32 = f32::from_bits(0x3c44_5aa3);

        let s = a - 1.0;
        let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
        let q = 1.0 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
        1.0 - ERX - ratio(p, q)
    } else {
        tail(a)
    };
    (1.0 - complement).copysign(x)
}

// 1.25 <= x < 1/0.35. The rounded square and its correction
// are evaluated separately, just as in the original erfc2.
#[inline(always)]
fn tail(x: f32) -> f32 {
    const RA0: f32 = f32::from_bits(0xbc21_a093);
    const RA1: f32 = f32::from_bits(0xbf31_a0b7);
    const RA2: f32 = f32::from_bits(0xc128_f022);
    const RA3: f32 = f32::from_bits(0xc279_8057);
    const RA4: f32 = f32::from_bits(0xc322_658c);
    const RA5: f32 = f32::from_bits(0xc338_9ae7);
    const RA6: f32 = f32::from_bits(0xc2a2_932b);
    const RA7: f32 = f32::from_bits(0xc11d_077e);
    const SA1: f32 = f32::from_bits(0x419d_35ce);
    const SA2: f32 = f32::from_bits(0x4309_a863);
    const SA3: f32 = f32::from_bits(0x43d9_486f);
    const SA4: f32 = f32::from_bits(0x4421_58c9);
    const SA5: f32 = f32::from_bits(0x43d6_810b);
    const SA6: f32 = f32::from_bits(0x42d9_451f);
    const SA7: f32 = f32::from_bits(0x40d2_3f7c);
    const SA8: f32 = f32::from_bits(0xbd77_7f97);

    let s = ratio(1.0, x * x);
    let r = RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7))))));
    let q = 1.0
        + s * (SA1
            + s * (SA2 + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8)))))));
    let z = f32::from_bits(x.to_bits() & 0xffff_e000);
    ratio(
        softmax_exp(-z * z - 0.5625) * softmax_exp((z - x) * (z + x) + ratio(r, q)),
        x,
    )
}

#[cfg(test)]
mod tests {
    use super::erf;

    fn check(bits: u32) {
        for sign in [0, 0x8000_0000] {
            let x = f32::from_bits(bits | sign);
            assert_eq!(erf(x).to_bits(), libm::erff(x).to_bits(), "{x}");
        }
    }

    #[test]
    fn branch_boundaries_and_finite_tails() {
        for center in [
            0x3180_0000,
            0x3f58_0000,
            0x3fa0_0000,
            0x4036_db6d,
            0x40c0_0000,
        ] {
            for bits in center - 1024..=center + 1024 {
                check(bits);
            }
        }
        for bits in (0..0x7f80_0000).step_by(32749) {
            check(bits);
        }
        check(0x7f80_0000);
        assert!(erf(f32::NAN).is_nan());
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "exhaustive release check")]
    fn matches_every_specialized_input_in_release() {
        for bits in (0x3180_0000..0x4036_db6d).chain(0x4080_0000..=0x40c0_0000) {
            check(bits);
        }
    }
}
