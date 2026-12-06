use nomi::{Error, graph::Span, qgraph::Op, quant::Rounding};

fn span(start: u32, len: u32) -> Span {
    Span { start, len }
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
