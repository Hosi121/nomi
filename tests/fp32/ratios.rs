use super::{Aligned, check, fp32_checked};
use nomi_esp_kernels::division::{normalize, quotient};

#[inline(never)]
fn scalar(x: f32, y: f32) -> f32 {
    x / y
}

#[inline(never)]
pub(super) fn run() {
    score_reduction();
    strided_scores();
    exponentials();
    bounded_division();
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

// Adjacent columns, padding and values beyond the first exception must
// survive both the partial exponential pass and a complete normalization.
#[inline(never)]
fn strided_scores() {
    use nomi_esp_kernels::softmax::{divide_bounded_strided, maximum_strided, prefix_strided};
    let mut cases = 0;
    for step in [1, 3, 8, 16, 24] {
        for col in 0..step {
            for stop in 0..=7 {
                let mut scores = [101.; 24 * 8];
                let mut expected = scores;
                let mut sum = 0.;
                for (i, x) in [-108., 0., -1., -0., -3., -17., -64.]
                    .into_iter()
                    .enumerate()
                {
                    let idx = col + i * step;
                    scores[idx] = if i == stop { -109. } else { x };
                    expected[idx] = scores[idx];
                    if i < stop {
                        expected[idx] = libm::expf(x * 0.5);
                        sum += expected[idx];
                    }
                }
                let lane = &mut scores[col..7 * step];
                let greatest = if stop == 1 { -0. } else { 0. };
                check(
                    c"stride_max",
                    cases,
                    0,
                    greatest,
                    maximum_strided(lane, step),
                );
                let (n, got) = prefix_strided(lane, step, 0.5, greatest);
                assert_eq!(n, stop);
                check(c"stride_sum", cases, n, sum, got);
                if n == 7 {
                    divide_bounded_strided(lane, step, sum);
                    for x in expected[col..7 * step].iter_mut().step_by(step) {
                        *x = scalar(*x, sum);
                    }
                }
                for (i, (&x, &y)) in expected.iter().zip(&scores).enumerate() {
                    check(c"stride_weights", cases, i, x, y);
                }
                cases += 1;
            }
        }
    }
    unsafe { fp32_checked(c"strided".as_ptr(), cases) }
}

/// Check the instructions executed by the S3, including the two exponent
/// cutoffs at which truncating after -0.5 selects the adjacent bin.
#[inline(never)]
fn exponentials() {
    use nomi_esp_kernels::softmax::prefix;
    unsafe extern "C" {
        fn fp32_yield();
    }
    let mut n = 0;
    for stop in [
        f32::from_bits(0xc2580001),
        -1000.,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        0.5,
    ] {
        for len in 0..=16 {
            let mut row = [
                0.,
                -0.,
                -1e-30,
                -0.125,
                f32::from_bits(0xb9000000),
                f32::from_bits(0xb9000001),
                f32::from_bits(0xbeb17218),
                f32::from_bits(0xbf851592),
                -1.125,
                -5.5,
                -13.,
                -31.,
                -32.,
                f32::from_bits(0xc2000001),
                -45.,
                -54.,
                0.,
                5.,
            ];
            row[len] = stop;
            let before = row;
            let (done, actual) = prefix(&mut row, 1., 0.);
            assert_eq!(done, len);
            let mut sum = 0.;
            for (i, (&orig, &got)) in before.iter().zip(&row).enumerate() {
                let expected = if i < len {
                    let e = libm::expf(orig);
                    sum += e;
                    e
                } else {
                    orig
                };
                check(c"prefix", len, i, expected, got);
            }
            check(c"sum", len, 0, sum, actual);
            n += 1;
        }
    }
    unsafe { fp32_checked(c"prefix".as_ptr(), n) };
    let full = option_env!("NOMI_CHECK_ALL_EXP") == Some("1");
    let step = if full { 1 } else { 1021 };
    let mut first = 0xb900_0001usize;
    let mut count: usize = 0;
    let mut row = Aligned([0.; 256]);
    while first <= 0xc258_0000 {
        let len = (0xc258_0001 - first).div_ceil(step).min(row.0.len());
        let slice = &mut row.0[..len];
        for (i, val) in slice.iter_mut().enumerate() {
            *val = f32::from_bits((first + i * step) as u32);
        }
        let (done, sum) = prefix(slice, 1., 0.);
        assert_eq!(done, len);
        let mut reference = 0.;
        for (i, &val) in slice.iter().enumerate() {
            let x = f32::from_bits((first + i * step) as u32);
            let expected = libm::expf(x);
            check(c"exp", first, i, expected, val);
            reference += expected;
        }
        check(c"sum", first, len, reference, sum);
        count += len;
        first += len * step;
        if count.is_multiple_of(1 << 18) {
            // Let IDF's idle task run during the exhaustive sweep.
            unsafe { fp32_yield() };
            if count.is_multiple_of(1 << 24) {
                unsafe { fp32_checked(c"exp_progress".as_ptr(), count) };
            }
        }
    }
    unsafe { fp32_checked(c"exp".as_ptr(), count) };
}

#[inline(never)]
fn bounded_division() {
    use nomi_esp_kernels::softmax::divide_bounded;
    let mut state = 4411_u32;
    let mut next = || {
        state = state.wrapping_mul(1103515245).wrapping_add(12345);
        state
    };
    let divisors = [
        0x3f80_0000,
        0x3f80_0001,
        0x3fff_ffff,
        0x4000_0000,
        0x4000_0001,
        0x44ab_4000,
        0x4b7f_ffff,
        0x4b80_0000,
    ];
    let limits = [
        0x1880_0000, // 2^-78
        0x1880_0001,
        libm::expf(-54.).to_bits(),
        0x2800_0000,
        0x2800_0001,
        0x3eaa_aaab,
        0x3eff_ffff,
        0x3f00_0000,
        0x3f7f_ffff,
        0x3f80_0000,
    ];
    let mut n = 0;
    for case in 0..4096 {
        let d = f32::from_bits(
            divisors
                .get(case)
                .copied()
                .unwrap_or(0x3f80_0000 + next() % 0x0c00_0001),
        );
        let mut row = Aligned(core::array::from_fn::<_, 70, _>(|i| {
            f32::from_bits(
                limits
                    .get(i)
                    .copied()
                    .unwrap_or(0x1880_0000 + next() % 0x2700_0001),
            )
        }));
        let before = row.0;
        let range = case % 4..68 - case % 5;
        divide_bounded(&mut row.0[range.clone()], d);
        for (i, (&a, &got)) in before.iter().zip(&row.0).enumerate() {
            check(
                c"bounded",
                case,
                i,
                if range.contains(&i) { scalar(a, d) } else { a },
                got,
            );
        }
        n += range.len();
    }
    unsafe { fp32_checked(c"bounded".as_ptr(), n) };
}
