//! Exercise both the integer shortcut and ordered recomputation on the chip.
use super::{Aligned, check};
use nomi::conv::{SerialPlanes, project_gelu384};

#[inline(never)]
pub(super) fn run() -> usize {
    const N: usize = 384;
    let mut input = Aligned([0.; 8 * N]);
    let mut weights = Aligned([0.; N]);
    let mut scratch = Aligned([0.; 4 * N + 6]);
    let mut actual = Aligned([f32::NAN; 12]);
    let mut cases = 0;
    let mut rng = 42_u32;
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32 - 8388608.) / 8388608.
    };
    for trial in 0..128 {
        let scale = 1u32 << (trial % 8);
        for v in &mut input.0 {
            *v = next() * scale as f32;
        }
        for w in &mut weights.0 {
            *w = next() * 0.125 / scale as f32;
        }
        if trial % 4 == 0 {
            weights.0.fill(0.);
            weights.0[N - 1] = 1.;
            for (lane, x) in input.0[8 * (N - 1)..].iter_mut().enumerate() {
                *x = if lane == (trial / 4) % 8 { 1. } else { -8. };
            }
        } else if trial % 4 == 1 {
            // Extremal 40-bit sums, with both signs and with cancellation.
            let almost_two = f32::from_bits(0x3fff_ffff);
            input.0.fill(almost_two);
            weights.0.fill(-almost_two);
            if trial % 8 == 1 {
                weights.0[..N / 2].fill(almost_two);
            }
        }
        for bias in [-32., -8., -6., -5.66, -5.5, 0., 32., 33.] {
            let offset = cases % 4;
            assert!(project_gelu384(
                &input.0,
                &weights.0,
                &[bias],
                &mut actual.0[..8],
                &mut scratch.0[offset..][..4 * N + 3],
                &SerialPlanes
            ));
            for (lane, &value) in actual.0[..8].iter().enumerate() {
                let mut sum = bias;
                for (&w, row) in weights.0.iter().zip(input.0.chunks_exact(8)) {
                    sum += w * row[lane];
                }
                let expected =
                    sum * 0.5 * (1. + libm::erff(sum * core::f32::consts::FRAC_1_SQRT_2));
                check(c"gelu", cases, lane, expected, value);
            }
            assert!(actual.0[8..].iter().all(|x| x.is_nan()));
            cases += 1;
        }
    }
    cases
}

#[test]
fn exact_gate() {
    assert_eq!(run(), 1024);
}

#[test]
fn rejects_unsupported_shapes_before_writing() {
    const N: usize = 384;
    let mut x = Aligned([1.; 8 * N]);
    let w = Aligned([-1.; N]);
    let y = &mut Aligned([123.; 8]);
    let mut scratch = Aligned([0.; 4 * N + 3]);
    let mut bad = |x: &[f32], w: &[f32], b: &[f32], tmp: &mut [f32]| {
        assert!(!project_gelu384(x, w, b, &mut y.0, tmp, &SerialPlanes));
        assert_eq!(y.0, [123.; 8]);
    };
    bad(&[], &w.0, &[0.], &mut scratch.0);
    bad(&x.0[N..], &w.0, &[0.], &mut scratch.0);
    bad(&x.0, &w.0[..N - 1], &[0.], &mut scratch.0);
    bad(&x.0, &w.0, &[], &mut scratch.0);
    bad(&x.0, &w.0, &[0.], &mut scratch.0[..4 * N - 1]);
    for z in [65536., -65536., f32::INFINITY, f32::NAN] {
        x.0[8 * N - 1] = z;
        bad(&x.0, &w.0, &[0.], &mut scratch.0);
    }
}
