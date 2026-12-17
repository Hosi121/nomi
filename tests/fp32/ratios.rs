use super::{Aligned, check, fp32_checked};
use nomi_esp_kernels::division::{normalize, quotient};

#[inline(never)]
fn scalar(x: f32, y: f32) -> f32 {
    x / y
}

#[inline(never)]
pub(super) fn run() {
    score_reduction();
    assert!(normalize(&mut [], 1.));
    let mut state = 124433u32;
    let mut next = || {
        state = state.wrapping_mul(1103515245).wrapping_add(12345);
        state
    };
    // Include both neighbors of the smallest normal and underflow ties.
    let limits = [
        0,
        1,
        0x7f_fffe,
        0x7f_ffff,
        0x80_0000,
        0x80_0001,
        0xff_ffff,
        0x100_0000,
        0x3eff_ffff,
        0x3f00_0000,
        0x3f00_0001,
        0x3f7f_ffff,
        0x3f80_0000,
    ];
    let divisors = [
        0x3f80_0000,
        0x3f80_0001,
        0x3fff_ffff,
        0x4000_0000,
        0x4000_0001,
        0x4040_0000,
        0x411f_ffff,
        0x447f_ffff,
        0x44ab_4000,
        0x4b7f_ffff,
        0x4b80_0000,
    ];
    let mut count = 0;
    let mut row = Aligned([0.; 69]);
    for case in 0..2048 {
        let seed = next();
        let bits = divisors
            .get(case)
            .copied()
            .unwrap_or(0x3f80_0000 + seed % 0x0c00_0001);
        let sum = f32::from_bits(bits);
        let n = if case < divisors.len() {
            64
        } else {
            1 + seed as usize % 64
        };
        let first = 1 + case % 4;
        for (i, v) in row.0.iter_mut().enumerate() {
            let sample = next() % 0x3f80_0001;
            *v = f32::from_bits(limits.get(i.wrapping_sub(first)).copied().unwrap_or(sample));
        }
        let mut expected = row.0;
        for x in &mut expected[first..first + n] {
            *x = scalar(*x, sum);
        }
        assert!(normalize(&mut row.0[first..first + n], sum));
        for (i, (&x, &y)) in expected.iter().zip(&row.0).enumerate() {
            check(c"normalize", case, i, x, y);
        }
        count += n;
    }
    for sum in [0., -1., 0.5, 16_777_218., f32::INFINITY, f32::NAN] {
        let original = row.0;
        assert!(!normalize(&mut row.0, sum));
        assert!(row.0 == original);
    }
    unsafe { fp32_checked(c"normalize".as_ptr(), count) };
    let samples = 1 << 18;
    for i in 0..samples {
        let x = f32::from_bits(next() % 0x3f80_0001);
        let d = f32::from_bits(0x3fc0_0000 + next() % 0x60_0001);
        check(c"ratio", i, 0, scalar(x, d), quotient(x, d));
    }
    unsafe { fp32_checked(c"ratio".as_ptr(), samples) };
}

#[inline(never)]
fn score_reduction() {
    use nomi_esp_kernels::softmax::{exp_shift, maximum};
    let mut count = 0;
    let mut row = Aligned([0.; 69]);
    for (i, x) in row.0.iter_mut().enumerate() {
        *x = ((i * 139 % 641) as f32 - 412.) / 39.;
    }
    for start in 0..4 {
        for len in 0..=64 {
            let part = &row.0[start..][..len];
            let first = part
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, |best, x| if x > best { x } else { best });
            check(c"maximum", start, len, first, maximum(part));
            count += 1;
        }
    }
    for (values, expected) in [
        ([f32::NAN, -0., 0.], -0.),
        ([0., f32::NAN, -0.], 0.),
        ([f32::NAN; 3], f32::NEG_INFINITY),
        ([-2., f32::INFINITY, 3.], f32::INFINITY),
    ] {
        check(c"maximum", count, 0, expected, maximum(&values));
        count += 1;
    }
    unsafe { fp32_checked(c"maximum".as_ptr(), count) };
    let mut count = 0;
    for exponent in 2..=115 {
        let center = -((exponent as f32) - 0.5) * core::f32::consts::LN_2;
        for bits in center.to_bits() - 3..=center.to_bits() + 3 {
            let x = f32::from_bits(bits.clamp(0xbf85_1593, 0xc2a0_0000));
            let expected = (core::f32::consts::LOG2_E * x - 0.5) as i32;
            check(
                c"shift",
                exponent,
                count,
                expected as f32,
                exp_shift(x) as f32,
            );
            count += 1;
        }
    }
    assert_eq!(exp_shift(-80.), -115);
    unsafe { fp32_checked(c"shift".as_ptr(), count + 1) };
}
