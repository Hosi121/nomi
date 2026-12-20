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

pub(super) fn intervals() -> usize {
    interval_lanes::<4>() + interval_lanes::<8>()
}

// Keep the two product tables in separate task stack frames.
#[inline(never)]
fn interval_lanes<const N: usize>() -> usize {
    use nomi::quant::interval_sums;
    let mut products = Aligned([[[0.; N]; 256]; 2]);
    for (i, row) in products.0.iter_mut().flatten().enumerate() {
        for (lane, dst) in row.iter_mut().enumerate() {
            *dst = (((i * 381 + lane * 517) % 813) as f32 - 409.) * 0.0137;
        }
    }
    let mut codes = Aligned([0u8; 6 * 128 + 4]);
    let mut out = Aligned([[0.; N]; 129]);
    let mut total = 0;
    for rows in [1, 3, 4, 5, 16, 63, 96, 128] {
        for seed in 0..128 {
            // Both word-aligned and unaligned records, including a final short tile.
            let start = seed / 64;
            let packed = &mut codes.0[start..][..6 * rows];
            for (i, b) in packed.iter_mut().enumerate() {
                *b = ((i * 337 + seed * 59) ^ ((i * 13) >> 2)) as u8;
            }
            out.0[rows] = [9.; N];
            interval_sums(&mut out.0[..rows], packed, &products.0).unwrap();
            for (r, got) in out.0[..rows].iter().enumerate() {
                let mut expected = [0.; N];
                for d in 0..8 {
                    let i = 3 * ((d / 4) * rows + r);
                    let q = &packed[i..];
                    let word =
                        usize::from(q[0]) | (usize::from(q[1]) << 8) | (usize::from(q[2]) << 16);
                    let col = d % 4;
                    let idx = 64 * col + ((word >> (6 * col)) & 63);
                    for (s, &p) in expected.iter_mut().zip(&products.0[d / 4][idx]) {
                        *s += p;
                    }
                }
                for (lane, (&want, &value)) in expected.iter().zip(got).enumerate() {
                    check(c"interval_sums", total, lane, want, value);
                }
                total += 1;
            }
            for &v in &out.0[rows] {
                check(c"interval_guard", total, rows, 9., v);
            }
        }
    }
    total
}

#[test]
fn intervals_match_each_ordered_lane_and_reject_incomplete_inputs() {
    use nomi::{Error, quant::interval_sums4};
    assert_eq!(intervals(), 2 * 40448);
    assert_eq!(
        nomi::quant::interval_sums(&mut [[]; 1], &[0; 3], &[[[]; 256]]),
        Err(Error::Length)
    );
    let mut wide = [[1.; 8]; 4];
    assert_eq!(
        nomi::quant::interval_sums(&mut wide, &[0; 11], &[[[0.; 8]; 256]]),
        Err(Error::Length)
    );
    assert_eq!(wide, [[1.; 8]; 4]);
    let mut dst = [[1.; 4]; 4];
    let table = [[[0.; 4]; 256]];
    for len in [0, 11, 13] {
        assert_eq!(
            interval_sums4(&mut dst, &[0; 13][..len], &table),
            Err(Error::Length)
        );
    }
    assert_eq!(interval_sums4(&mut [], &[], &table), Err(Error::Length));
    assert_eq!(interval_sums4(&mut dst, &[], &[]), Err(Error::Length));
    assert_eq!(dst, [[1.; 4]; 4]);
}
