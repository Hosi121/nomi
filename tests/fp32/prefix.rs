use super::{Aligned, check};
use nomi::quant::half_prefix_sums4;

#[inline(never)]
pub(super) fn run() -> usize {
    let mut tables = Aligned([[[0.; 4]; 256]; 2]);
    for (index, row) in tables.0.iter_mut().flatten().enumerate() {
        for (lane, dst) in row.iter_mut().enumerate() {
            let code = ((index * 251 + lane * 31) % 1021) as f32;
            *dst = (code - 541.) * 0.00031;
        }
    }
    let mut scores = Aligned([[1.; 4]; 129]);
    let mut high = [0u8; 128 * 4];
    let mut total = 0;
    for n in [1, 7, 17, 24, 96, 128] {
        for seed in 0..=255 {
            for (i, h) in high.iter_mut().enumerate() {
                *h = (i * 47 + 7 * seed) as u8 & !64;
            }
            high[n * (seed % 4) + (seed / 4) % n] = seed as u8;
            scores.0[n] = [5.; 4];
            half_prefix_sums4(&mut scores.0[..n], &high[..4 * n], &tables.0).unwrap();
            for (id, row) in scores.0[..n].iter().enumerate() {
                let mut expected = [0.; 4];
                for (d, plane) in high[..4 * n].chunks_exact(n).enumerate() {
                    let h = plane[id];
                    if h & 64 != 0 {
                        expected.fill(f32::NAN);
                        break;
                    }
                    let index = usize::from(h) + 64 * (d % 2);
                    for (s, x) in expected.iter_mut().zip(tables.0[d / 2][index]) {
                        *s += x;
                    }
                }
                for (lane, (&want, &got)) in expected.iter().zip(row).enumerate() {
                    let ok = want.is_nan() && got.is_nan();
                    if !ok {
                        check(c"half_prefix", total, lane, want, got);
                    }
                }
                total += 1;
            }
            for &value in &scores.0[n] {
                check(c"prefix_guard", total, n, 5., value);
            }
        }
    }
    total
}
#[test]
fn every_prefix_and_partial_rows_keep_the_same_order() {
    assert_eq!(run(), 69888);
    assert!(half_prefix_sums4(&mut [[0.; 4]], &[1], &[[[0.; 4]; 256]]).is_err());
}

#[test]
fn invalid_shapes_do_not_modify_outputs() {
    let mut sums = [[1.; 4]; 2];
    let table = [[[1.; 4]; 256]; 1];
    for n in [0, 1, 3, 5, 8] {
        assert!(half_prefix_sums4(&mut sums, &[1; 8][..n], &table).is_err());
    }
    assert!(half_prefix_sums4(&mut [], &[], &table).is_err());
    assert!(half_prefix_sums4(&mut sums, &[], &[]).is_err());
    assert_eq!(sums, [[1.; 4]; 2]);
}
