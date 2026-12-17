use nomi::{Error, graph::Span, qgraph::Op, quant::Rounding};

fn span(start: u32, len: u32) -> Span {
    Span { start, len }
}

#[test]
fn expanding_projection_handles_an_exact_prefix_and_rejects_unsafe_splits() {
    let op = |start, rows, channels, filters| Op::Conv {
        src: span(16, rows * channels),
        dst: span(start, rows * filters),
        hwc: [1, rows, channels],
        kernel: [1, 1],
        pad: [0, 0],
        stride: [1, 1],
        groups: 1,
        weights: span(filters * 4, channels * filters),
        bias: span(0, filters * 4),
        shifts: span((4 + channels) * filters, filters),
        lut: None,
    };
    let (rows, channels, filters) = (3, 160, 480);
    let mut params = vec![0u32; (filters * (channels + 5) / 4) as usize];
    let data = bytemuck::cast_slice_mut::<_, u8>(&mut params);
    data[1920..78720].fill(1);
    data[78720..].fill(3);
    let mut arena = [77; 16 + 480 + 1440];
    for (i, row) in arena[16..496].chunks_exact_mut(160).enumerate() {
        row.fill(i as i8 - 1);
    }
    let mut expected = arena;
    for rule in [Rounding::HalfEven, Rounding::HalfUp] {
        op(496, rows, channels, filters)
            .execute(data, rule, &mut expected)
            .unwrap();
        let mut actual = arena;
        op(16, rows, channels, filters)
            .execute(data, rule, &mut actual)
            .unwrap();
        assert_eq!(actual[16..1456], expected[496..]);
        assert_eq!(actual[..16], arena[..16]);
        assert_eq!(actual[1456..], arena[1456..]);
        for invalid in [op(16, 3, 160, 479), op(16, 2, 161, 480), op(16, 1, 0, 16)] {
            let mut untouched = arena;
            assert_eq!(
                invalid.execute(data, rule, &mut untouched),
                Err(Error::InvalidShape)
            );
            assert_eq!(untouched, arena);
        }
    }
}

#[test]
fn parameter_free_relu_covers_all_signed_inputs() {
    let mut arena = [0i8; 512];
    for (i, value) in arena[..256].iter_mut().enumerate() {
        *value = i as i8;
    }
    for rounding in [Rounding::HalfUp, Rounding::HalfEven] {
        arena[256..].fill(-1);
        let relu = Op::Lut {
            src: span(0, 256),
            dst: span(256, 256),
            table: nomi::qgraph::Lookup::RELU,
        };
        relu.execute(&[], rounding, &mut arena).unwrap();
        for (&x, &actual) in arena[..256].iter().zip(&arena[256..]) {
            assert_eq!(actual, x.max(0));
        }
    }
}

#[test]
fn activation_banks_check_all_columns_and_reject_a_partial_last_word() {
    let mut bank = [0u8; 1024];
    for (i, word) in bank.chunks_exact_mut(4).enumerate() {
        for (column, byte) in word.iter_mut().enumerate() {
            *byte = (i as u8)
                .rotate_left(column as u32)
                .wrapping_add(column as u8);
        }
    }
    for column in 0..4 {
        let op = Op::Lut {
            src: span(0, 256),
            dst: span(256, 256),
            table: span(column, 1021),
        };
        let legacy = Op::Lut {
            src: span(0, 256),
            dst: span(256, 256),
            table: span(0, 256),
        };
        let compact: [u8; 256] = core::array::from_fn(|i| {
            ((i ^ 128) as u8)
                .rotate_left(column)
                .wrapping_add(column as u8)
        });
        for rounding in [Rounding::HalfUp, Rounding::HalfEven] {
            let mut a = [0; 512];
            for (i, v) in a[..256].iter_mut().enumerate() {
                *v = i as i8;
            }
            let mut expected = a;
            legacy.execute(&compact, rounding, &mut expected).unwrap();
            assert_eq!(
                op.execute(&bank[..1023], rounding, &mut a),
                Err(Error::Length)
            );
            assert_eq!(a[256..], [0; 256]);
            op.execute(&bank, rounding, &mut a).unwrap();
            assert_eq!(a, expected);
            for (i, &v) in a[256..].iter().enumerate() {
                assert_eq!(
                    v as u8,
                    (i as u8).rotate_left(column).wrapping_add(column as u8)
                );
            }
        }
    }
}

#[test]
fn packed_conv_requantizes_each_channel_and_applies_lut_after_rounding() {
    let mut data = [0u32; 68];
    let data = bytemuck::cast_slice_mut::<_, u8>(&mut data);
    data[8..12].copy_from_slice(&[1, 1, 0, 0]);
    data[12..14].copy_from_slice(&[1, 1]);
    for v in -128i16..=127 {
        data[16 + (128 + v) as usize] = v.saturating_add(1).min(127) as i8 as u8;
    }
    let op = Op::Conv {
        src: span(0, 4),
        dst: span(4, 4),
        weights: span(8, 4),
        bias: span(0, 8),
        shifts: span(12, 2),
        hwc: [1, 2, 2],
        kernel: [1, 1],
        stride: [1, 1],
        pad: [0, 0],
        groups: 1,
        lut: Some(span(16, 256)),
    };
    let mut arena = [1, 0, -3, 0, 0, 0, 0, 0];
    op.execute(data, Rounding::HalfEven, &mut arena).unwrap();
    assert_eq!(&arena[4..], &[1, 1, -1, -1]);
    op.execute(data, Rounding::HalfUp, &mut arena).unwrap();
    assert_eq!(&arena[4..], &[2, 2, 0, 0]);
}

#[test]
fn strided_copy_checks_both_endpoints_before_writing() {
    let op = Op::Copy {
        src: span(0, 4),
        dst: span(4, 4),
        dims: [1, 1, 1, 2, 2],
        read: [0, 0, 0, 1, 2],
        write: [0, 0, 0, 2, 1],
        from: 1,
        to: 0,
    };
    let mut a = [3i8; 8];
    assert_eq!(
        op.execute(&[], Rounding::HalfUp, &mut a),
        Err(Error::Length)
    );
    assert_eq!(a, [3; 8]);
}

#[test]
fn pointwise_reads_nearest_and_dense_parts_then_requantizes_once() {
    let mut constants = [0u32; 2];
    let raw = bytemuck::cast_slice_mut::<_, u8>(&mut constants);
    raw[4..8].copy_from_slice(&[1, 1, 1, 1]);
    let op = Op::JoinedPointwise {
        sources: [span(0, 2), span(2, 4), span(0, 0), span(0, 0)],
        channels: [2, 1, 0, 0],
        upsample: 1,
        spatial: [2, 2],
        dst: span(6, 4),
        weights: span(4, 3),
        bias: span(0, 4),
        shifts: span(7, 1),
        lut: None,
    };
    let mut arena = [126, 127, -127, -126, 0, 1, 0, 0, 0, 0];
    op.execute(raw, Rounding::HalfEven, &mut arena).unwrap();
    assert_eq!(&arena[6..], &[63, 64, 126, 127]);
}

#[test]
fn s3_qacc_tiles_cover_worst_case_inputs_without_a_twenty_bit_overflow() {
    use nomi::qgraph::s3_tile_limit;
    assert_eq!(s3_tile_limit(&[-128; 256]), 1);
    assert_eq!(s3_tile_limit(&[127; 256]), 2);
    let weights: Vec<i8> = (0..37 * 256)
        .map(|i| ((i * 17 + i / 41) % 79) as i8 - 39)
        .collect();
    let limit = s3_tile_limit(&weights);
    assert!(limit > 2);
    for offset in 0..37 * 16 {
        let tiles = if offset % 16 == 0 { limit } else { limit - 1 };
        let n = (tiles * 16).min(37 * 16 - offset);
        let mut sums = [0i32; 16];
        for tap in weights[offset * 16..][..n * 16].chunks_exact(16) {
            for (sum, &w) in sums.iter_mut().zip(tap) {
                *sum += 128 * i32::from(w.unsigned_abs());
            }
        }
        assert!(sums.into_iter().max().unwrap() <= 524287);
    }
}

#[test]
fn nearest_projection_preserves_both_source_orders_across_row_boundaries() {
    let mut constants = [0u32; 2];
    let data = bytemuck::cast_slice_mut::<_, u8>(&mut constants);
    data[..4].copy_from_slice(&3i32.to_le_bytes());
    data[6] = 1;
    let coarse = [2, -5, 7, 11, -17, 19];
    let dense: Vec<i8> = (0..24).map(|i| (i * 3 - 32) as i8).collect();
    for low in [0, 1] {
        let mut sources = [span(0, 6), span(6, 24), span(0, 0), span(0, 0)];
        data[4 + low] = 5;
        data[5 - low] = (-3i8) as u8;
        sources.swap(0, low);
        let op = Op::JoinedPointwise {
            sources,
            channels: [1, 1, 0, 0],
            upsample: 1 << low,
            spatial: [4, 6],
            dst: span(30, 24),
            weights: span(4, 2),
            bias: span(0, 4),
            shifts: span(6, 1),
            lut: None,
        };
        let mut arena = [0; 54];
        arena[..6].copy_from_slice(&coarse);
        arena[6..30].copy_from_slice(&dense);
        op.execute(data, Rounding::HalfUp, &mut arena).unwrap();
        for (p, &v) in arena[30..].iter().enumerate() {
            let c = coarse[(p / 6 / 2) * 3 + p % 6 / 2];
            let sum = 3 + 5 * i32::from(c) - 3 * i32::from(dense[p]);
            assert_eq!(i32::from(v), ((sum + 1) >> 1).clamp(-128, 127));
        }
    }
}

#[test]
fn packed_s3_bias_accounts_for_rounding_and_every_signed_lane() {
    use nomi::qgraph::pack_s3_bias;
    let bias = core::array::from_fn(|i| (i as i32 - 7) * 55555);
    let packed = pack_s3_bias(&[0; 16], &bias, 3).unwrap();
    for (lane, b) in bias.into_iter().enumerate() {
        let bit = lane % 8 * 20;
        let word = lane / 8 * 8 + bit / 32;
        let pair = u64::from(packed[word]) | (u64::from(packed[word + 1]) << 32);
        let decoded = (((pair >> (bit % 32)) as u32) << 12) as i32 >> 12;
        assert_eq!(decoded, b + 4);
    }
    assert!(pack_s3_bias(&[-128; 16], &[524287 - 16384 - 1; 16], 1).is_some());
    assert!(pack_s3_bias(&[-128; 16], &[524287 - 16384; 16], 1).is_none());
    assert!(pack_s3_bias(&[1; 16], &[i32::MIN; 16], 0).is_none());
    assert!(pack_s3_bias(&[0; 16], &[i32::MAX; 16], 1).is_none());
}

#[test]
fn softmax_preserves_signed_distances_and_separate_rounding_steps() {
    let mut data = [0f32; 256];
    for (i, t) in data.iter_mut().enumerate() {
        *t = if i == 0 {
            1.0
        } else {
            ((i * 3) % 113) as f32 / 112.0
        };
    }
    let scores: [i8; 512] =
        core::array::from_fn(|i| if i < 256 { i as i8 } else { i as i8 | -128 });
    let mut arena = [0i8; 1024];
    arena[..512].copy_from_slice(&scores);
    for mode in [Rounding::HalfEven, Rounding::HalfUp] {
        let softmax = |scale| Op::Softmax {
            src: span(0, 512),
            dst: span(512, 512),
            width: 256,
            exp_table: span(0, 1024),
            inv_output_scale: scale,
        };
        for scale in [2048.0, -512.0] {
            softmax(scale)
                .execute(bytemuck::cast_slice(&data), mode, &mut arena)
                .unwrap();
            for (row, out) in scores.chunks_exact(256).zip(arena[512..].chunks_exact(256)) {
                let max = i16::from(*row.iter().max().unwrap());
                let exp = |v| data[(max - i16::from(v)) as usize];
                let sum = row.iter().fold(0.0, |s, &v| s + exp(v));
                for (&v, &actual) in row.iter().zip(out) {
                    assert_eq!(actual, mode.to_i8(exp(v) * (1.0 / sum) * scale));
                }
            }
        }
        // A flat row at this scale gives exactly 0.5 in every lane.
        let uniform = [1.0f32; 256];
        softmax(128.0)
            .execute(bytemuck::cast_slice(&uniform), mode, &mut arena)
            .unwrap();
        assert_eq!(arena[512..], [i8::from(mode == Rounding::HalfUp); 512]);
        assert_eq!(arena[..512], scores);
    }
}

#[test]
fn packed_matrix_covers_unaligned_rows_dynamic_panels_and_scalar_column_tails() {
    for (m, k, n) in [
        (3usize, 19usize, 35usize),
        (3, 7, 17),
        (2, 32, 16),
        (1, 5, 7),
    ] {
        let mut source = vec![0i8; 2 * (m * k + k * n)];
        for (i, v) in source.iter_mut().enumerate() {
            *v = (i.wrapping_mul(113).wrapping_add(29) as u8) as i8;
        }
        let right = 2 * m * k;
        let dst = source.len();
        let mut packed = source.clone();
        for batch in 0..2 {
            for j in 0..n {
                for i in 0..k {
                    let p = if j < n / 16 * 16 {
                        (j / 16 * k + i) * 16 + j % 16
                    } else {
                        j * k + i
                    };
                    packed[right + batch * k * n + p] = source[right + batch * k * n + i * n + j];
                }
            }
        }
        let run = |mut arena: Vec<i8>, packed, rounding| {
            arena.resize(dst + 2 * m * n, 0);
            let op = Op::MatMul {
                left: span(0, right as u32),
                right: span(right as u32, (2 * k * n) as u32),
                dst: span(dst as u32, (2 * m * n) as u32),
                m: m as u32,
                k: k as u32,
                n: n as u32,
                shift: 8,
                packed,
            };
            op.execute(&[], rounding, &mut arena).unwrap();
            arena[dst..].to_vec()
        };
        for mode in [Rounding::HalfEven, Rounding::HalfUp] {
            assert_eq!(
                run(source.clone(), false, mode),
                run(packed.clone(), true, mode)
            );
        }
    }
}

#[test]
fn row_reader_retries_and_checks_each_source_extent_before_calling_back() {
    use nomi::qgraph::{MAGIC, Model};

    fn pack(offset: u32) -> Vec<u32> {
        let mut ops = Vec::new();
        for (dst, offset) in [(span(0, 3), 0), (span(3, 3), offset)] {
            let mut buffer = [0; 32];
            ops.extend_from_slice(
                postcard::to_slice(&Op::ReadInput { dst, offset }, &mut buffer).unwrap(),
            );
        }
        let mut bytes = MAGIC.to_vec();
        for word in [
            6,
            5,
            0,
            0,
            1,
            ops.len() as u32,
            0,
            nomi::qgraph::STREAM_INPUT,
            0,
            6,
            0,
        ] {
            bytes.extend(word.to_le_bytes());
        }
        bytes.extend(ops);
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        bytes
            .chunks_exact(4)
            .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
            .collect()
    }

    let words = pack(2);
    let model = Model::load(bytemuck::cast_slice(&words)).unwrap();
    assert_eq!(model.operation_count(), Ok(2));
    assert!(matches!(
        model.prepare(&mut [Op::EMPTY]),
        Err(Error::ScratchTooSmall { required: 2 })
    ));
    let mut slots = [const { Op::EMPTY }; 3];
    let prepared = model.prepare(&mut slots).unwrap();
    assert_eq!(prepared.operation_count(), Ok(2));
    assert_eq!(prepared.operations().count(), 2);
    for model in [&model, &prepared] {
        assert_eq!(model.input_bytes(), 5);
        assert!(model.streams_input());
        let mut arena = [0; 6];
        assert_eq!(model.run(&mut arena), Err(Error::ReadFailed));
        assert_eq!(
            model.run_from_reader(&mut arena, |offset, dst| {
                if offset != 0 {
                    return Err(Error::ReadFailed);
                }
                dst.fill(9);
                Ok(())
            }),
            Err(Error::ReadFailed)
        );
        model
            .run_from_reader(&mut arena, |offset, dst| {
                dst.copy_from_slice(&[1, 2, 3, 4, 5][offset..][..dst.len()]);
                Ok(())
            })
            .unwrap();
        assert_eq!(arena, [1, 2, 3, 3, 4, 5]);

        let mut observed = Vec::new();
        model
            .run_observed(
                &mut arena,
                |offset, dst| {
                    dst.copy_from_slice(&[9, 8, 7, 6, 5][offset..][..dst.len()]);
                    Ok(())
                },
                |dst| {
                    observed.push(dst.to_vec());
                    Ok(())
                },
                &nomi::qgraph::Portable,
                &nomi::qgraph::Serial,
            )
            .unwrap();
        assert_eq!(observed, [[9, 8, 7], [7, 6, 5]]);
        let mut reads = 0;
        let result = model.run_observed(
            &mut arena,
            |_, dst| {
                reads += 1;
                dst.fill(1);
                Ok(())
            },
            |_| Err(Error::ReadFailed),
            &nomi::qgraph::Portable,
            &nomi::qgraph::Serial,
        );
        assert_eq!((result, reads), (Err(Error::ReadFailed), 1));
    }

    // Metadata can be valid while the serialized plan contains an invalid enum.
    let mut broken = words.clone();
    bytemuck::cast_slice_mut::<u32, u8>(&mut broken)[52] = 127;
    let broken = Model::load(bytemuck::cast_slice(&broken)).unwrap();
    assert_eq!(broken.operation_count(), Err(Error::InvalidModel));
    assert!(matches!(
        broken.prepare(&mut slots),
        Err(Error::InvalidModel)
    ));

    let bad = pack(u32::MAX);
    let mut calls = 0;
    let result = Model::load(bytemuck::cast_slice(&bad))
        .unwrap()
        .run_from_reader(&mut [0; 6], |_, _| {
            calls += 1;
            Ok(())
        });
    assert_eq!((result, calls), (Err(Error::Length), 1));
}

#[cfg(feature = "espdl-transformer")]
#[test]
fn proposal_selection_is_stable_at_the_cutoff_and_preserves_invalid_anchors() {
    use nomi::qgraph::{detector::DetectorOp, wide::Operand};
    let mut arena = [0i8; 20];
    arena[..8].copy_from_slice(&[-4, 4, 4, -3, 7, 1, 4, 4]);
    let indices = span(8, 8);
    Op::Detector(DetectorOp::ProposalIndices {
        logits: span(0, 8),
        dst: indices,
        classes: 2,
    })
    .execute(&[], Rounding::HalfEven, &mut arena)
    .unwrap();
    assert_eq!(&arena[8..16], &[2, 0, 0, 0, 0, 0, 0, 0]);
    let anchors: [i16; 4] = [32767, 0, -12, 0];
    Op::Detector(DetectorOp::Gather {
        indices,
        source: Operand::Constant(span(0, 8)),
        dst: span(16, 4),
        cols: 1,
        wide: true,
        out16: true,
        anchor: true,
        shift: 1,
    })
    .execute(
        bytemuck::cast_slice(&anchors),
        Rounding::HalfEven,
        &mut arena,
    )
    .unwrap();
    assert_eq!(
        bytemuck::cast_slice::<i8, u8>(&arena[16..]),
        &[250, 255, 255, 127]
    );
}

#[cfg(feature = "espdl-transformer")]
#[test]
fn bilinear_half_pixel_edges_and_half_even_ties() {
    use nomi::qgraph::tensor::TensorOp;
    let mut arena = [0; 20];
    arena[..4].copy_from_slice(&[0, 2, 4, 6]);
    Op::Tensor(TensorOp::Bilinear {
        src: span(0, 4),
        dst: span(4, 16),
        hwc: [2, 2, 1],
        output: [4, 4],
    })
    .execute(&[], Rounding::HalfEven, &mut arena)
    .unwrap();
    assert_eq!(
        &arena[4..],
        &[0, 0, 2, 2, 1, 2, 2, 3, 3, 4, 4, 5, 4, 4, 6, 6]
    );
}

#[test]
#[cfg(feature = "espdl-transformer")]
fn narrow_bilinear_rows_match_unrounded_four_tap_interpolation() {
    use nomi::qgraph::tensor::TensorOp;
    for (h, w, c, s) in [
        (1, 1, 1, 2),
        (3, 5, 2, 4),
        (5, 1, 4, 8),
        (1, 4, 3, 16),
        (2, 3, 2, 32),
        (2, 2, 1, 64),
    ] {
        let (oh, ow) = (h * s, w * s);
        let n = h * w * c;
        let mut data = vec![0i8; n + oh * ow * c];
        for (i, v) in data[..n].iter_mut().enumerate() {
            *v = (i * 47 + 127) as i8;
        }
        let op = Op::Tensor(TensorOp::Bilinear {
            src: span(0, n as u32),
            dst: span(n as u32, (oh * ow * c) as u32),
            hwc: [h as u32, w as u32, c as u32],
            output: [oh as u32, ow as u32],
        });
        let pos = |i: usize, size: usize| {
            let p = ((i as f32 + 0.5) / s as f32 - 0.5).clamp(0., (size - 1) as f32);
            let f = p - p.floor();
            [(p as usize, 1. - f), (p.ceil() as usize, f)]
        };
        for round in [Rounding::HalfUp, Rounding::HalfEven] {
            data[n..].fill(-3);
            op.execute(&[], round, &mut data).unwrap();
            for (index, &actual) in data[n..].iter().enumerate() {
                let mut expected = 0.;
                for (y, wy) in pos(index / c / ow, h) {
                    for (x, wx) in pos(index / c % ow, w) {
                        expected += f32::from(data[(y * w + x) * c + index % c]) * wy * wx;
                    }
                }
                assert_eq!(
                    actual,
                    round.to_i8(expected),
                    "{h}x{w}x{c} scale {s} at {index}"
                );
            }
        }
    }
}

#[test]
fn padded_single_pixel_classifier_exceeds_patch_capacity_and_writes_only_live_lanes() {
    let channels = 1280;
    let mut arena = vec![0i8; channels + 16];
    for (i, x) in arena[..channels].iter_mut().enumerate() {
        *x = (i % 13) as i8 - 6;
    }
    let mut bank = vec![0u8; channels * 16 + 11 * 5];
    let biases = channels * 16;
    for (j, w) in bank[..biases].iter_mut().enumerate() {
        *w = ((j % 17) as i8 - 8) as u8;
    }
    bank[biases + 44..].fill(3);
    let op = Op::AlignedConv {
        src: span(0, channels as u32),
        dst: span(channels as u32, 11),
        weights: span(0, biases as u32),
        bias: span(biases as u32, 44),
        shifts: span((biases + 44) as u32, 11),
        hwc: [1, 1, channels as u32],
        kernel: [1; 2],
        stride: [1; 2],
        pad: [0; 2],
        groups: 1,
        lut: None,
    };
    for rounding in [Rounding::HalfEven, Rounding::HalfUp] {
        arena[channels..].fill(-91);
        op.execute(&bank, rounding, &mut arena).unwrap();
        for lane in 0..11 {
            let total: i32 = arena[..channels]
                .iter()
                .zip(bank[..biases].chunks_exact(16))
                .map(|(&v, filter)| i32::from(v) * i32::from(filter[lane] as i8))
                .sum();
            assert_eq!(arena[channels + lane], rounding.to_i8(total as f32 / 8.));
        }
        assert_eq!(&arena[channels + 11..], &[-91; 5]);
    }
}
