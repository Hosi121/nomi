use nomi::{
    Error, Image,
    conv::{Conv2d, Layer, run_pointwise_pair, tile_elements},
    quant::{Requant, Rounding},
};

mod common;

fn image(c: usize, h: usize, w: usize) -> Image {
    Image {
        channels: c,
        height: h,
        width: w,
    }
}

#[test]
fn packed_3x3_clips_halo_and_clears_unused_lanes() {
    use nomi::conv::{SerialPlanes, pack_3x3};
    let shape = image(2, 4, 3);
    let input: Vec<_> = (1..=24).map(|v| v as f32).collect();
    let mut packed = [f32::NAN; 2 * 9 * 8];
    pack_3x3(shape, 1..3, &input, 1, 8, &mut packed, &common::TwoThreads).unwrap();
    for (tap, strip) in packed.chunks_exact(8).enumerate() {
        for (i, &got) in strip.iter().enumerate() {
            let row = (i + 1) / 3 + tap % 9 / 3;
            let col = (i + 1) % 3 + tap % 3;
            let expected = if i < 5 && (1..=3).contains(&col) {
                input[12 * (tap / 9) + row * 3 + col - 1]
            } else {
                0.
            };
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }
    for (rows, data, first, pitch) in [
        (1..3, &input[1..], 0, 8),
        (1..3, &input[..], 6, 8),
        (1..3, &input[..], 0, 0),
        (1..3, &input[..], 0, usize::MAX),
        (0..5, &input[..], 0, 8),
    ] {
        assert!(pack_3x3(shape, rows, data, first, pitch, &mut packed, &SerialPlanes).is_err());
    }
}

#[test]
fn sparse_windows_preserve_order_across_partial_worker_tiles() {
    let shape = Conv2d::new(image(3, 5, 103), 64, [3; 2], [1; 2], [1; 2], 1).unwrap();
    let input: Vec<_> = (0..3 * 5 * 103)
        .map(|i| match i % 7 {
            0 => (i % 13) as f32 / 7.,
            2 => -0.,
            5 => -1.25,
            _ => 0.,
        })
        .collect();
    let weights: Vec<_> = (0..shape.weight_elements())
        .map(|i| (i % 53) as f32 / 11. - 2.)
        .collect();
    let layer = Layer::fp32(shape, &weights, &[0.; 64], false).unwrap();
    let mut expected = vec![0.; 64 * 5 * 103];
    layer.run_reference(&input, &mut expected).unwrap();
    let plan = layer.sparse_band(&input, 0..5).unwrap();
    let n = plan.scratch_elements();
    let mut scratch = vec![f32::NAN; n + 1];
    let mut out = vec![f32::NAN; expected.len()];
    assert_eq!(
        plan.run(&mut out, &mut scratch[..n - 1], &common::TwoThreads),
        Err(Error::ScratchTooSmall { required: n })
    );
    assert_eq!(
        plan.run(&mut out[1..], &mut scratch, &common::TwoThreads),
        Err(Error::Length)
    );
    assert!(out.iter().all(|x| x.is_nan()));
    plan.run(&mut out, &mut scratch, &common::TwoThreads)
        .unwrap();
    assert!(
        out.iter()
            .zip(&expected)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    assert!(scratch[n].is_nan());
}

#[test]
fn sparse_windows_decline_dense_and_exceptional_bands() {
    let shape = Conv2d::new(image(1, 3, 5), 64, [3; 2], [1; 2], [1; 2], 1).unwrap();
    let mut weights = [1.; 64 * 9];
    let layer = Layer::fp32(shape, &weights, &[0.; 64], false).unwrap();
    assert!(layer.sparse_band(&[0.; 15], 0..3).is_some());
    assert!(layer.sparse_band(&[1.; 15], 0..3).is_none());
    assert!(layer.sparse_band(&[0.; 14], 0..3).is_none());
    assert!(layer.sparse_band(&[0.; 15], 0..4).is_none());
    let mut input = [0.; 15];
    input[13] = f32::INFINITY;
    assert!(layer.sparse_band(&input, 0..3).is_none());
    for (bias, weight, silu) in [
        (-0., 1., false),
        (0., f32::INFINITY, false),
        (0., f32::NAN, false),
        (0., 1., true),
    ] {
        weights[9] = weight;
        let b = [bias; 64];
        let layer = Layer::fp32(shape, &weights, &b, silu).unwrap();
        assert!(layer.sparse_band(&[0.; 15], 0..3).is_none());
    }
}

#[test]
fn rounding_including_negative_ties_and_saturation() {
    for (mode, expected) in [
        (Rounding::HalfEven, [-2, -2, 0, 0, 2, 2]),
        (Rounding::HalfUp, [-2, -1, 0, 1, 2, 3]),
    ] {
        let q = Requant::new(1, mode).unwrap();
        assert_eq!([-5, -3, -1, 1, 3, 5].map(|x| q.apply(x)), expected);
        for shift in [-31, -1, 0, 1, 7, 16, 31] {
            let q = Requant::new(shift, mode).unwrap();
            for n in [i32::MIN, -10001, -127, 0, 127, 10001, i32::MAX] {
                let scaled = f64::from(n) * 2.0_f64.powi(-i32::from(shift));
                let expected = match mode {
                    Rounding::HalfEven => scaled.round_ties_even(),
                    Rounding::HalfUp => (scaled + 0.5).floor(),
                };
                assert_eq!(q.apply(n), expected.clamp(-128., 127.) as i8);
            }
        }
    }
}

#[test]
fn grouped_convolution_matches_independent_padded_sum() {
    let shape = Conv2d::new(image(4, 5, 6), 6, [2, 3], [2, 1], [2, 1], 2).unwrap();
    let i = (0..120)
        .map(|i| ((i * 11) % 17) as f32 - 8.)
        .collect::<Vec<_>>();
    let w = (0..shape.weight_elements())
        .map(|j| ((j * 13) % 5) as f32 - 2.)
        .collect::<Vec<_>>();
    let bias = [1., 2., 3., 4., 5., 6.];
    let mut out = vec![0.; shape.output().elements().unwrap()];
    Layer::fp32(shape, &w, &bias, false)
        .unwrap()
        .run(&i, &mut out)
        .unwrap();
    let h = shape.output().height;
    let width = shape.output().width;
    for c in 0..6 {
        for y in 0..h {
            for x in 0..width {
                let mut expect = bias[c];
                for z in 0..2 {
                    for dy in 0..2 {
                        for dx in 0..3 {
                            let iy = (y * 2 + dy) as isize - 2;
                            let ix = (x + dx) as isize - 1;
                            if (0..5).contains(&iy) && (0..6).contains(&ix) {
                                expect += w[((c * 2 + z) * 2 + dy) * 3 + dx]
                                    * i[((c / 3 * 2 + z) * 5 + iy as usize) * 6 + ix as usize];
                            }
                        }
                    }
                }
                assert_eq!(out[(c * h + y) * width + x], expect);
            }
        }
    }
}

#[test]
fn strip_sizes_keep_quantization_and_lut_boundaries() {
    let a = Conv2d::new(image(2, 7, 5), 4, [3, 3], [1, 1], [1, 1], 1).unwrap();
    let b = Conv2d::new(a.output(), 6, [1, 1], [1, 1], [0, 0], 2).unwrap();
    let input = (0..70).map(|i| (i * 79) as i8).collect::<Vec<_>>();
    let w1 = (0..a.weight_elements())
        .map(|i| (i % 11) as i8 - 5)
        .collect::<Vec<_>>();
    let w2 = (0..b.weight_elements())
        .map(|i| (i % 7) as i8 - 3)
        .collect::<Vec<_>>();
    let lut = core::array::from_fn(|i| (i as i16 - 128).max(-5) as i8);
    let q1 = [Requant::new(4, Rounding::HalfEven).unwrap(); 4];
    let q2 = [Requant::new(2, Rounding::HalfUp).unwrap(); 6];
    let first = Layer::int8(a, &w1, &[0; 4], &q1, Some(&lut)).unwrap();
    let next = Layer::int8(b, &w2, &[0; 6], &q2, None).unwrap();
    let mut full = vec![0; a.output().elements().unwrap()];
    let mut expected = vec![0; b.output().elements().unwrap()];
    first.run(&input, &mut full).unwrap();
    next.run(&full, &mut expected).unwrap();
    for rows in [1, 2, 3, 7, 19, usize::MAX] {
        let n = tile_elements(a.output(), rows).unwrap();
        let mut scratch = vec![0; n];
        let mut out = vec![0; expected.len()];
        assert_eq!(
            run_pointwise_pair(&first, &next, &input, &mut out, rows, &mut scratch[..n - 1]),
            Err(Error::ScratchTooSmall { required: n })
        );
        assert!(out.iter().all(|&v| v == 0));
        run_pointwise_pair(&first, &next, &input, &mut out, rows, &mut scratch).unwrap();
        assert_eq!(out, expected);
    }
}

#[test]
fn invalid_shapes_and_accumulators_are_rejected_at_preparation() {
    assert!(Conv2d::new(image(2, 4, 4), 3, [3, 3], [1, 1], [0, 0], 2).is_err());
    assert!(Conv2d::new(image(1, 1, usize::MAX), 1, [1, 1], [1, 1], [1, 1], 1).is_err());
    let shape = Conv2d::new(image(1, 1, 1), 1, [1, 1], [1, 1], [0, 0], 1).unwrap();
    let q = [Requant::new(1, Rounding::HalfEven).unwrap()];
    assert!(matches!(
        Layer::int8(shape, &[1], &[i32::MAX], &q, None),
        Err(Error::InvalidQuantization)
    ));
}

#[test]
fn planar_kernel_keeps_fp32_results_for_padding_stride_and_groups() {
    for (kernel, stride, pad, groups) in [
        ([1, 1], [1, 1], [0, 0], 1),
        ([3, 3], [2, 2], [1, 1], 1),
        ([2, 3], [1, 3], [3, 2], 2),
        ([3, 3], [1, 1], [1, 1], 4),
    ] {
        let s = Conv2d::new(image(4, 7, 9), 8, kernel, stride, pad, groups).unwrap();
        let input = (0..s.input().elements().unwrap())
            .map(|i| ((i * 7 % 179) as f32 - 50.) / 31.)
            .collect::<Vec<_>>();
        let w = (0..s.weight_elements())
            .map(|i| ((i * 3 % 53) as f32 - 25.) / 17.)
            .collect::<Vec<_>>();
        let l = Layer::fp32(s, &w, &[0.13; 8], true).unwrap();
        let mut actual = vec![0.; s.output().elements().unwrap()];
        let mut expected = actual.clone();
        l.run(&input, &mut actual).unwrap();
        l.run_reference(&input, &mut expected).unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
fn fp32_tiles_match_each_ordered_sum_at_edges_and_channel_tails() {
    for width in 1..=18 {
        for (k, s) in [(1, 1), (3, 1), (3, 2)] {
            let shape =
                Conv2d::new(image(10, 3, width), 4, [k, k], [s, s], [k / 2, k / 2], 2).unwrap();
            let data = |n| {
                (0..n)
                    .map(|i: usize| ((i * 17 % 71) as f32 - 34.) / 13.)
                    .collect::<Vec<_>>()
            };
            let x = data(shape.input().elements().unwrap());
            let w = data(shape.weight_elements());
            let l = Layer::fp32(shape, &w, &[0.3, -0.9, 1., -1.], false).unwrap();
            let mut got = vec![0.; shape.output().elements().unwrap()];
            let mut want = got.clone();
            l.run_reference(&x, &mut want).unwrap();
            l.run(&x, &mut got).unwrap();
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "width {width}, kernel {k}, stride {s}"
            );
        }
    }
}

#[test]
fn channel_streaming_matches_two_full_convolutions_across_group_and_source_boundaries() {
    use nomi::conv::{channel_pair_scratch, run_channel_pair, run_channel_pair_rows};
    for (g1, g2) in [(1, 1), (2, 3), (4, 6)] {
        let mid_channels = if g1 == 4 { 12 } else { 6 };
        let a = Conv2d::new(image(4, 7, 9), mid_channels, [3, 3], [2, 1], [1, 1], g1).unwrap();
        let b = Conv2d::new(a.output(), 12, [3, 3], [1, 2], [1, 1], g2).unwrap();
        let data = |n: usize| {
            (0..n)
                .map(|j| ((j * 17 % 43) as f32 - 21.) / 13.)
                .collect::<Vec<_>>()
        };
        let (wa, ba, wb, bb) = (
            data(a.weight_elements()),
            data(mid_channels),
            data(b.weight_elements()),
            data(12),
        );
        let (la, lb) = (
            Layer::fp32(a, &wa, &ba, true).unwrap(),
            Layer::fp32(b, &wb, &bb, true).unwrap(),
        );
        let x = data(a.input().elements().unwrap());
        let mut mid = vec![0.; a.output().elements().unwrap()];
        let mut expected = vec![0.; b.output().elements().unwrap()];
        la.run(&x, &mut mid).unwrap();
        lb.run(&mid, &mut expected).unwrap();
        let mut actual = vec![f32::NAN; expected.len()];
        let plane = a.output().width * a.output().height;
        let mut scratch = vec![f32::NAN; plane];
        let input = [&x[..63], &x[63..189], &x[189..]];
        run_channel_pair(&la, &lb, &input, &mut actual, &mut scratch).unwrap();
        assert_eq!(actual, expected);
        for rows in [1, 2, 3, 11] {
            let required =
                channel_pair_scratch(a.output(), 3, 1, rows.min(b.output().height)).unwrap();
            let mut strip = vec![f32::NAN; required];
            run_channel_pair_rows(&la, &lb, &input, &mut actual, rows, &mut strip).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(
                run_channel_pair_rows(
                    &la,
                    &lb,
                    &input,
                    &mut actual,
                    rows,
                    &mut strip[..required - 1]
                ),
                Err(Error::ScratchTooSmall { required })
            );
        }
        assert_eq!(
            run_channel_pair(&la, &lb, &input, &mut actual, &mut scratch[..plane - 1]),
            Err(Error::ScratchTooSmall { required: plane })
        );
    }
}

#[test]
fn native_requantization_matches_wide_reference_at_ties_and_saturation() {
    use nomi::quant::{Requant, Rounding};
    for shift in -31i8..=31 {
        for round in [Rounding::HalfUp, Rounding::HalfEven] {
            let q = Requant::new(shift, round).unwrap();
            let check = |v: i32| {
                let x = i64::from(v);
                let w = if shift <= 0 {
                    x << -shift
                } else {
                    let divisor = 1i64 << shift;
                    let floor = x.div_euclid(divisor);
                    let twice = x.rem_euclid(divisor) * 2;
                    floor
                        + i64::from(
                            twice > divisor
                                || (twice == divisor
                                    && (round == Rounding::HalfUp || floor % 2 != 0)),
                        )
                };
                assert_eq!(q.apply(v), w.clamp(-128, 127) as i8);
            };
            for v in [i32::MIN, i32::MIN + 1, i32::MAX - 1, i32::MAX] {
                check(v);
            }
            for i in -132i64..=132 {
                for offset in [-1, 0, 1] {
                    let divisor = 1i64 << shift.max(0);
                    if let Ok(v) = i32::try_from(i * divisor + divisor / 2 + offset) {
                        check(v);
                    }
                }
            }
        }
    }
}

#[test]
fn tiled_attention_matches_two_dense_products_for_partial_tiles_and_heads() {
    use nomi::attention::{QUERY_TILE, Shape};
    for queries in 1..=9 {
        let (heads, depth, channels, keys) = (2, 3, 5, 7);
        let values = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed % 37) as f32 - 18.) / 13.)
                .collect()
        };
        let q = values(heads * depth * queries, 7);
        let k = values(heads * depth * keys, 9);
        let v = values(heads * channels * keys, 5);
        let mut expected = vec![0.; heads * channels * queries];
        for h in 0..heads {
            for query in 0..queries {
                let mut scores = vec![0.; keys];
                for (pos, score) in scores.iter_mut().enumerate() {
                    for d in 0..depth {
                        *score +=
                            q[(h * depth + d) * queries + query] * k[(h * depth + d) * keys + pos];
                    }
                    *score *= 0.3;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.;
                for p in &mut scores {
                    *p = libm::expf(*p - max);
                    sum += *p;
                }
                for p in &mut scores {
                    *p /= sum;
                }
                for c in 0..channels {
                    for pos in 0..keys {
                        expected[(h * channels + c) * queries + query] +=
                            v[(h * channels + c) * keys + pos] * scores[pos];
                    }
                }
            }
        }
        let shape = Shape {
            heads,
            depth,
            channels,
            queries,
            keys,
        };
        let mut got = vec![0.; expected.len()];
        let mut work = vec![0.; keys * if queries == 1 { 1 } else { QUERY_TILE }];
        shape
            .run([&q, &k, &v], &mut got, &mut work, 0.3, || {})
            .unwrap();
        assert_eq!(got, expected);
        assert!(
            shape
                .run([&q, &k, &v], &mut got, &mut work[1..], 0.3, || {})
                .is_err()
        );
    }
}

#[test]
fn single_query_can_release_the_keys_before_mixing_values() {
    use nomi::{
        Error,
        attention::{mix_values, query_weights},
    };

    let mut row = [f32::NAN; 3];
    let mut out = [f32::NAN; 2];
    let mut tile = [1., 2., 0., -1., 0., 1.];
    let q = [2., -1.];
    query_weights(&q, &tile, &mut row, 0.5).unwrap();
    let p = [libm::expf(-0.5), 1., libm::expf(-2.5)];
    let expected = p.map(|v| v / (p[0] + p[1] + p[2]));
    assert_eq!(row.map(f32::to_bits), expected.map(f32::to_bits));
    tile = [2., -3., 0., 0., 0., 1.];
    mix_values(&row, &tile, &mut out).unwrap();
    assert_eq!(out, [2. * expected[0] - 3. * expected[1], expected[2]]);

    assert_eq!(
        query_weights(&[], &[], &mut row, 1.),
        Err(Error::InvalidShape)
    );
    assert_eq!(
        query_weights(&q, &tile[1..], &mut row, 1.),
        Err(Error::Length)
    );
    assert_eq!(mix_values(&[], &[], &mut out), Err(Error::InvalidShape));
    assert_eq!(mix_values(&row, &tile[1..], &mut out), Err(Error::Length));
    assert_eq!(row, expected);
    assert_eq!(out, [2. * expected[0] - 3. * expected[1], expected[2]]);
}

#[test]
fn parallel_attention_covers_partial_query_tiles_and_odd_work_groups() {
    use nomi::{
        Error,
        attention::{QUERY_TILE, Shape},
        conv::{PlaneExecutor, PlaneJob, SerialPlanes},
    };
    struct Two;
    impl PlaneExecutor for Two {
        fn parallelism(&self, jobs: usize, _: usize) -> usize {
            jobs.min(2)
        }
        fn for_each(
            &self,
            dst: &mut [f32],
            plane: usize,
            _: usize,
            checkpoint: &mut dyn FnMut(),
            job: &PlaneJob<'_>,
        ) {
            checkpoint();
            common::TwoThreads.for_each(dst, plane, 0, &mut || {}, job);
        }
    }
    for (heads, keys) in [
        (1, 7),
        (2, 7),
        (2, 16),
        (2, 17),
        (3, 7),
        (8, 11),
        (6, 1500),
        (11, 17),
    ] {
        for queries in [1, 4, 5, 7, 28, 33, 37] {
            let shape = Shape {
                heads,
                queries,
                keys,
                depth: 3,
                channels: 5,
            };
            let vals = |n| {
                (0..n)
                    .map(|i| ((13 * i + 1) % 29) as f32 / 13. - 0.75)
                    .collect::<Vec<_>>()
            };
            let q = vals(heads * shape.depth * queries);
            let k = vals(heads * shape.depth * shape.keys);
            let v = vals(heads * shape.channels * shape.keys);
            let qkv = [&q[..], &k[..], &v[..]];
            let mut expected = vec![0.; heads * shape.channels * queries];
            let mut actual = vec![f32::NAN; expected.len()];
            let mut serial = vec![0.; shape.keys * if queries == 1 { 1 } else { QUERY_TILE }];
            assert_eq!(shape.scratch_elements(&SerialPlanes).unwrap(), serial.len());
            shape
                .run(qkv, &mut expected, &mut serial, 0.3, || {})
                .unwrap();
            let need = shape.scratch_elements(&Two).unwrap();
            if queries == 1 && keys > 16 && heads > 1 {
                // Each worker keeps one score per key and one output
                // per channel of up to four complete heads.
                assert_eq!(need, 2 * (keys + (heads / 2).min(4) * shape.channels));
            }
            let mut storage = vec![f32::INFINITY; need + 2];
            assert_eq!(need == 0, heads % 2 == 0 && keys <= 16);
            if need > 0 {
                assert_eq!(
                    shape.run_scheduled(
                        qkv,
                        &mut actual,
                        &mut storage[1..need],
                        0.3,
                        &Two,
                        &mut || {}
                    ),
                    Err(Error::ScratchTooSmall { required: need })
                );
            } else {
                assert_eq!(
                    shape.run_scheduled(qkv, &mut actual[1..], &mut [], 0.3, &Two, &mut || {}),
                    Err(Error::Length)
                );
            }
            let caller = std::thread::current().id();
            shape
                .run_scheduled(
                    qkv,
                    &mut actual,
                    &mut storage[1..1 + need],
                    0.3,
                    &Two,
                    &mut || {
                        assert_eq!(std::thread::current().id(), caller);
                    },
                )
                .unwrap();
            assert_eq!(storage[0], f32::INFINITY);
            assert_eq!(storage[need + 1], f32::INFINITY);
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}

#[test]
fn rectified_bands_match_all_ordered_sums_and_keep_partial_strips_in_bounds() {
    if nomi::conv::POINTWISE_FMA {
        return;
    }
    for (width, rows) in [(1, 0..1), (8, 1..2), (17, 2..5), (113, 0..3), (518, 1..2)] {
        let shape = Conv2d::new(image(32, 5, width), 32, [3; 2], [1; 2], [1; 2], 1).unwrap();
        let halo = shape.input_rows(rows.clone()).unwrap();
        let input: Vec<_> = (0..32 * halo.len() * width)
            .map(|i| {
                if i % 129 == 11 {
                    -0.
                } else {
                    (i * 347 % 1997) as f32 / 1137. - 0.2
                }
            })
            .collect();
        let weights: Vec<_> = (0..shape.weight_elements())
            .map(|i| {
                let v = (i * 773 % 1229) as f32 / 647. - 0.85;
                match i / 288 % 4 {
                    0 => -v.abs(),
                    1 => v.abs(),
                    2 => v,
                    _ => 0.,
                }
            })
            .collect();
        let bias: [f32; 32] =
            core::array::from_fn(|i| if i % 4 == 3 { -0. } else { (i % 7) as f32 - 3. });
        let layer = Layer::fp32(shape, &weights, &bias, false).unwrap();
        let mut expected = vec![0.; 32 * rows.len() * width];
        layer
            .run_band_scheduled(
                &input,
                rows.clone(),
                &mut expected,
                &nomi::conv::SerialPlanes,
            )
            .unwrap();
        let plan = layer.relu_band(&input, rows).unwrap();
        let n = plan.scratch_elements();
        let mut scratch = vec![f32::NAN; n + 4];
        let mut output = vec![f32::NAN; expected.len()];
        assert_eq!(
            plan.run(&mut output, &mut scratch[..n - 1], &common::TwoThreads),
            Err(Error::ScratchTooSmall { required: n })
        );
        assert_eq!(
            plan.run(&mut output[1..], &mut scratch, &common::TwoThreads),
            Err(Error::Length)
        );
        assert!(output.iter().all(|x| x.is_nan()));
        for offset in 0..4 {
            output.fill(f32::NAN);
            scratch.fill(f32::NAN);
            plan.run(
                &mut output,
                &mut scratch[offset..offset + n],
                &common::TwoThreads,
            )
            .unwrap();
            assert!(
                scratch[..offset]
                    .iter()
                    .chain(&scratch[n + offset..])
                    .all(|v| v.is_nan())
            );
            for (i, (&a, &b)) in output.iter().zip(&expected).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.max(0.).to_bits(),
                    "width {width}, offset {offset}, element {i}"
                );
            }
        }
    }
}

#[test]
fn rectified_bands_bound_rounding_and_decline_unsupported_ranges() {
    let shape = Conv2d::new(image(32, 1, 8), 32, [3; 2], [1; 2], [1; 2], 1).unwrap();
    let mut weights = vec![1.; shape.weight_elements()];
    let mut input = [1.; 32 * 8];
    let mut bias = [0.; 32];
    let eligible = |x: &[f32], w: &[f32], b: &[f32], silu| {
        let l = Layer::fp32(shape, w, b, silu).unwrap();
        l.relu_band(x, 0..1).is_some()
    };
    assert!(!eligible(&input, &weights, &bias, true));
    assert!(!eligible(&input[1..], &weights, &bias, false));
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2f32.powi(33)] {
        input[255] = v;
        assert!(!eligible(&input, &weights, &bias, false));
        input[255] = 1.;
        weights[233] = v;
        assert!(!eligible(&input, &weights, &bias, false));
        weights[233] = 1.;
        bias[31] = v;
        assert!(!eligible(&input, &weights, &bias, false));
        bias[31] = 0.;
    }
    if nomi::conv::POINTWISE_FMA {
        assert!(!eligible(&input, &weights, &bias, false));
        return;
    }
    bias[31] = 1024.;
    assert!(eligible(&input, &weights, &bias, false));
    bias[31] = f32::from_bits(1024f32.to_bits() + 1);
    assert!(!eligible(&input, &weights, &bias, false));
    // Each interior column is just above or below the zero crossing.
    for e in [-32, 0, 32] {
        let a = f32::from_bits(2f32.to_bits() - 1) * 2f32.powi(e);
        input.fill(a);
        weights.fill(-a);
        let mut sum = 0.;
        for _ in 0..96 {
            sum += a * a;
        }
        for (i, v) in bias.iter_mut().enumerate() {
            *v = f32::from_bits(sum.to_bits() + i as u32 - 16);
        }
        let l = Layer::fp32(shape, &weights, &bias, false).unwrap();
        let mut expected = [0.; 256];
        l.run_reference(&input, &mut expected).unwrap();
        let p = l.relu_band(&input, 0..1).unwrap();
        let mut actual = [f32::NAN; 256];
        p.run(
            &mut actual,
            &mut vec![f32::NAN; p.scratch_elements()],
            &nomi::conv::SerialPlanes,
        )
        .unwrap();
        assert_eq!(
            actual.map(f32::to_bits),
            expected.map(|x| x.max(0.).to_bits())
        );
    }
}

#[test]
fn cached_attention_matches_each_causal_prefix_without_exposing_future_rows() {
    use nomi::{
        Error,
        attention::{Shape, mix_values, query_weights},
        conv::SerialPlanes,
    };
    let cases = [
        (1, 1, 1, 1, 1),
        (3, 3, 5, 2, 5),
        (6, 64, 64, 4, 4),
        (6, 64, 64, 1, 32),
        (6, 64, 64, 4, 227),
    ];
    for (heads, depth, channels, n, keys) in cases {
        let width = heads * (depth + channels);
        let shape = Shape {
            heads,
            depth,
            channels,
            queries: n,
            keys,
        };
        let data = |i: usize| ((i * 17989 % 641) as f32 - 322.) / 121.;
        let query: Vec<_> = (0..n * heads * depth).map(data).collect();
        let history: Vec<_> = (0..width * keys).map(|i| data(2 * i + 5)).collect();
        let mut output = vec![f32::NAN; n * heads * channels];
        let required = n * keys * heads;
        let mut scratch = vec![f32::NAN; required + 1];
        let mut expected = Vec::new();
        for i in 0..n {
            let active = keys - n + i + 1;
            for h in 0..heads {
                let plane = |offset: usize, count: usize| {
                    let mut packed = Vec::new();
                    for d in 0..count {
                        packed.extend((0..active).map(|j| history[j * width + offset + d]));
                    }
                    packed
                };
                let k = plane(h * depth, depth);
                let v = plane(heads * depth + h * channels, channels);
                let mut scores = vec![0.; active];
                let mut dst = vec![0.; channels];
                query_weights(
                    &query[(i * heads + h) * depth..][..depth],
                    &k,
                    &mut scores,
                    0.125,
                )
                .unwrap();
                mix_values(&scores, &v, &mut dst).unwrap();
                expected.extend(dst);
            }
        }
        assert_eq!(
            shape.run_cached(
                &query,
                &history,
                &mut output,
                &mut scratch[..required - 1],
                0.125,
                &SerialPlanes
            ),
            Err(Error::ScratchTooSmall { required })
        );
        assert_eq!(
            shape.run_cached(
                &query,
                &history[1..],
                &mut output,
                &mut scratch,
                0.125,
                &SerialPlanes
            ),
            Err(Error::Length)
        );
        assert!(output.iter().all(|x| x.is_nan()));
        shape
            .run_cached(
                &query,
                &history,
                &mut output,
                &mut scratch,
                0.125,
                &SerialPlanes,
            )
            .unwrap();
        assert!(scratch[required].is_nan());
        for (&a, &b) in output.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        if n > 1 {
            let mut poisoned = history;
            poisoned[(keys - 1) * width..].fill(f32::NAN);
            shape
                .run_cached(
                    &query,
                    &poisoned,
                    &mut output,
                    &mut scratch,
                    0.125,
                    &SerialPlanes,
                )
                .unwrap();
            let before = (n - 1) * heads * channels;
            assert_eq!(output[..before], expected[..before]);
            assert!(output[before..].iter().all(|v| v.is_nan()));
        }
    }
    let shape = Shape {
        heads: 1,
        depth: 1,
        channels: 1,
        queries: 2,
        keys: 1,
    };
    assert_eq!(
        shape.run_cached(&[], &[], &mut [], &mut [], 1., &SerialPlanes),
        Err(Error::InvalidShape)
    );
    let huge = Shape {
        queries: 1,
        depth: usize::MAX,
        ..shape
    };
    assert_eq!(
        huge.run_cached(&[], &[], &mut [], &mut [], 1., &SerialPlanes),
        Err(Error::SizeOverflow)
    );
}
