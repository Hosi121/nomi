//! Check both ends of the shifted QACC range, every winning lane,
//! cancellation and integer truncation near the sign threshold.
use super::{Aligned, check};
use nomi_esp_kernels::relu::{pack8, project8, screen8, truncate};

#[inline(never)]
pub(super) fn run() -> usize {
    check_length::<288, { 288 * 8 }>()
        + check_length::<384, { 384 * 8 }>()
        + packed::<288, { 288 * 8 }>()
        + packed::<384, { 384 * 8 }>()
}

#[inline(never)]
fn check_length<const N: usize, const T: usize>() -> usize {
    let mut x = Aligned([0i16; T]);
    let mut w = Aligned([0i16; N]);
    let mut cases = 0;
    for sign in [-1i16, 1] {
        w.0.fill(sign * 32767);
        x.0.fill(32767);
        for n in [0, 1, 2, 3, N] {
            x.0[..8 * n].fill(-32767);
            check_screen(cases, &x.0, &w.0, 24);
            cases += 1;
        }
    }
    w.0.fill(32767);
    w.0[N - 1] = 1;
    for shift in 8..=24 {
        let unit = 1i64 << shift;
        // These sums are representable even at the largest shift.
        for (i, limit) in [-16384, -6, -1, 0, 1, 6, 16384].into_iter().enumerate() {
            for rem in [-1, 0, 1, unit / 2, unit - 1] {
                let winner = (i + shift as usize) % 8;
                for lane in 0..8 {
                    let target = if lane == winner {
                        limit * unit + rem
                    } else {
                        -18000 * unit
                    };
                    let mut whole = target / 32767;
                    for term in 0..N - 1 {
                        let v = whole.clamp(-32767, 32767);
                        x.0[term * 8 + lane] = v as i16;
                        whole -= v;
                    }
                    assert_eq!(whole, 0);
                    x.0[(N - 1) * 8 + lane] = (target % 32767) as i16;
                }
                check_screen(cases, &x.0, &w.0, shift);
                cases += 1;
            }
        }
    }
    cases
}

fn check_screen(case: usize, x: &[i16], w: &[i16], shift: u32) {
    let best = (0..8)
        .map(|i| {
            w.iter()
                .enumerate()
                .map(|(k, &v)| v as i64 * x[8 * k + i] as i64)
                .sum::<i64>()
                >> shift
        })
        .max()
        .unwrap();
    check(
        c"relu_shift",
        case,
        0,
        best as f32,
        screen8(x, w, shift) as f32,
    );
}

#[inline(never)]
fn packed<const N: usize, const T: usize>() -> usize {
    let mut src = Aligned([0f32; 384 * 12]);
    let mut q = Aligned([0i16; T]);
    let mut out = Aligned([f32::NAN; 12]);
    let mut weights = [0f32; N];
    for (i, v) in src.0.iter_mut().enumerate() {
        *v = ((i * 349 % 65535) as f32 - 32767.9375) / 64.;
    }
    for (i, v) in weights.iter_mut().enumerate() {
        *v = ((i * 97 % 191) as f32 - 95.) / 17.;
    }
    pack8(&mut q.0, &src.0, 12, 64.);
    for (i, &a) in q.0.iter().enumerate() {
        let v = src.0[i / 8 * 12 + i % 8] * 64.;
        check(c"relu_pack", 0, i, (v as i16) as f32, a as f32);
        check(c"relu_trunc", 0, i, (v as i16) as f32, truncate(v) as f32);
    }
    project8(&mut out.0[..8], &src.0, &weights, 12, -0.25);
    for (i, &v) in out.0.iter().enumerate() {
        let expected = if i >= 8 {
            f32::NAN
        } else {
            weights
                .iter()
                .enumerate()
                .fold(-0.25, |s, (k, &w)| s + w * src.0[12 * k + i])
        };
        check(c"relu_project", 0, i, expected, v);
    }
    1
}
