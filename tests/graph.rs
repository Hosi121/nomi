mod common;
use common::TwoThreads;
use nomi::{
    Error,
    graph::{Op, Span},
};

fn span(start: u32, len: u32) -> Span {
    Span { start, len }
}

#[test]
fn transpose_then_batched_matmul() {
    let mut arena = [0.0; 32];
    arena[..8].copy_from_slice(&[1., 2., 3., 4., 5., 6., 7., 8.]);
    Op::TransposeLast {
        src: span(0, 8),
        dst: span(8, 8),
        rows: 2,
        cols: 2,
    }
    .execute(&[], &mut arena)
    .unwrap();
    Op::MatMul {
        left: span(0, 8),
        right: span(8, 8),
        dst: span(16, 8),
        m: 2,
        k: 2,
        n: 2,
    }
    .execute(&[], &mut arena)
    .unwrap();
    assert_eq!(arena[16..24], [5., 11., 11., 25., 61., 83., 83., 113.]);
}

#[test]
fn aliasing_and_overflowing_dimensions_are_rejected() {
    let mut arena = [0.; 4];
    let op = Op::Add {
        left: span(0, 2),
        right: span(0, 2),
        dst: span(1, 2),
    };
    assert_eq!(op.execute(&[], &mut arena), Err(Error::InvalidModel));
    let op = Op::CopyBlocks {
        src: span(0, 2),
        dst: span(2, 2),
        from_block: 2,
        to_block: 2,
        from: u32::MAX,
        to: 0,
        count: 1,
    };
    assert_eq!(op.execute(&[], &mut arena), Err(Error::InvalidShape));
}

#[test]
fn relu_can_donate_a_complete_span_and_rejects_partial_overlap() {
    let src = span(0, 5);
    let mut arena = [-4., -0., 0., 2., f32::NAN, 0., 0., 0., 0., 0.];
    Op::Relu {
        src,
        dst: span(5, 5),
    }
    .execute(&[], &mut arena)
    .unwrap();
    Op::Relu { src, dst: src }.execute(&[], &mut arena).unwrap();
    assert!(
        arena[..5]
            .iter()
            .zip(&arena[5..])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(
        Op::Relu {
            src,
            dst: span(2, 5)
        }
        .execute(&[], &mut arena),
        Err(Error::InvalidModel)
    );
}

#[test]
fn segmented_pointwise_accumulates_in_channel_order() {
    let mut arena = [2., 3., 4., 5., 6., 7., 0., 0., 0., 0.];
    let weights = [2., -1., 3., 4., 5., -6., 1., -2.];
    let part = |src, first| Op::PointwisePart {
        src,
        dst: span(6, 4),
        weights: span(0, 6),
        bias: span(6, 2),
        first_channel: first,
        plane: 2,
        silu: false,
    };
    part(span(0, 4), 0).execute(&weights, &mut arena).unwrap();
    part(span(4, 2), 2).execute(&weights, &mut arena).unwrap();
    assert_eq!(&arena[6..], &[19., 23., -10., -7.]);
}

#[test]
fn streamed_convolutions_reread_halos_and_can_retry_after_a_read_error() {
    use nomi::{
        Image,
        conv::{Conv2d, Layer},
        graph::{ConvParams, MAGIC, Model},
    };
    let shape = Image {
        channels: 2,
        height: 9,
        width: 5,
    };
    let a = Conv2d::new(shape, 4, [3, 3], [1, 1], [1, 1], 2).unwrap();
    let b = Conv2d::new(a.output(), 2, [3, 3], [2, 1], [1, 1], 2).unwrap();
    let w = (0..a.weight_elements() + b.weight_elements())
        .map(|i| ((i * 19 % 37) as f32 - 17.) / 13.)
        .collect::<Vec<_>>();
    let (aw, bw) = w.split_at(a.weight_elements());
    let x = (0..shape.elements().unwrap())
        .map(|i| ((i * 13 % 31) as f32 - 5.) / 17.)
        .collect::<Vec<_>>();
    let n = b.output().elements().unwrap();
    let mut mid = vec![0.; a.output().elements().unwrap()];
    let mut want = vec![0.; n];
    Layer::fp32(a, aw, &[1.; 4], true)
        .unwrap()
        .run_reference(&x, &mut mid)
        .unwrap();
    Layer::fp32(b, bw, &[-1.; 2], false)
        .unwrap()
        .run_reference(&mid, &mut want)
        .unwrap();
    let rows = 2u32;
    let scratch = 5 * 5 + 2 * 7 * 5;
    let op = Op::InputConvPairRows {
        dst: span(scratch, n as u32),
        scratch: span(0, scratch),
        rows,
        chw: [2, 9, 5],
        first: ConvParams {
            weights: span(0, aw.len() as u32),
            bias: span(w.len() as u32, 4),
            kernel: [3; 2],
            stride: [1; 2],
            pad: [1; 2],
            groups: 2,
            silu: true,
        },
        next: ConvParams {
            weights: span(aw.len() as u32, bw.len() as u32),
            bias: span(w.len() as u32 + 4, 2),
            kernel: [3; 2],
            stride: [2, 1],
            pad: [1; 2],
            groups: 2,
            silu: false,
        },
    };
    let mut op_buf = [0u8; 128];
    let encoded = postcard::to_slice(&op, &mut op_buf).unwrap();
    let mut raw = MAGIC.to_vec();
    for v in [
        scratch + n as u32,
        0,
        0,
        1,
        encoded.len() as u32,
        w.len() as u32 + 6,
        scratch,
        n as u32,
    ] {
        raw.extend(v.to_le_bytes());
    }
    raw.extend_from_slice(encoded);
    raw.resize(raw.len().next_multiple_of(4), 0);
    for v in w.iter().copied().chain([1.; 4]).chain([-1.; 2]) {
        raw.extend(v.to_le_bytes());
    }
    let model = Model::load(&raw).unwrap();
    assert_eq!(model.input_elements(), Ok(x.len()));
    let mut arena = vec![f32::NAN; model.arena_elements()];
    let mut calls = 0;
    let bad = model.run_from_reader(
        &mut arena,
        |off, dst| {
            calls += 1;
            if calls == 3 {
                return Err(Error::ReadFailed);
            }
            dst.copy_from_slice(&x[off..off + dst.len()]);
            Ok(())
        },
        || {},
        || {},
    );
    assert_eq!(bad, Err(Error::ReadFailed));
    assert_eq!(model.run(&mut arena), Err(Error::ReadFailed));
    model
        .run_from_reader(
            &mut arena,
            |off, dst| {
                assert_eq!(off % shape.width, 0);
                assert!(dst.len() <= 7 * shape.width);
                dst.copy_from_slice(&x[off..off + dst.len()]);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();
    assert_eq!(model.output(0).unwrap().read(&arena).unwrap(), want);

    let caller = std::thread::current().id();
    let mut done = 0;
    arena.fill(f32::NAN);
    model
        .run_from_reader_scheduled(
            &mut arena,
            |off, dst| {
                assert_eq!(std::thread::current().id(), caller);
                dst.copy_from_slice(&x[off..off + dst.len()]);
                Ok(())
            },
            || done += 1,
            || assert_eq!(std::thread::current().id(), caller),
            &TwoThreads,
        )
        .unwrap();
    assert_eq!(done, 1);
    assert_eq!(model.output(0).unwrap().read(&arena).unwrap(), want);
}

#[test]
fn in_place_projection_matches_resident_bits_across_tail_tiles_and_plane_edges() {
    use nomi::graph::{ConvParams, Op, Span};
    for (c, h, w) in [(1, 1, 1), (3, 1, 9), (4, 5, 7)] {
        let n = c * h * w;
        let src = Span { start: 0, len: n };
        let dst = Span { start: n, len: n };
        for (kernel, pad, groups, work) in [([1, 1], [0, 0], 1, 3 * c), ([3, 3], [1, 1], c, h * w)]
        {
            let weights = Span {
                start: 0,
                len: c * c / groups * kernel[0] * kernel[1],
            };
            let bias = Span {
                start: weights.len,
                len: c,
            };
            let values: Vec<_> = (0..n).map(|i| (i as f32 - 17.) / 11.).collect();
            let bank: Vec<_> = (0..weights.len + c)
                .map(|i| ((i * 17 % 41) as f32 - 21.) / 19.)
                .collect();
            for silu in [false, true] {
                let params = ConvParams {
                    weights,
                    bias,
                    kernel,
                    stride: [1, 1],
                    pad,
                    groups,
                    silu,
                };
                let chw = [c, h, w];
                let mut separate = [values.as_slice(), &vec![0.; n as usize]].concat();
                Op::Conv {
                    src,
                    dst,
                    weights,
                    bias,
                    chw,
                    kernel,
                    stride: [1, 1],
                    pad,
                    groups,
                    silu,
                }
                .execute(&bank, &mut separate)
                .unwrap();
                let scratch = Span {
                    start: n + 1,
                    len: work,
                };
                let mut shared = values.clone();
                shared.resize((n + work + 2) as usize, 789.);
                Op::InPlaceConv {
                    data: src,
                    scratch,
                    chw,
                    params,
                }
                .execute(&bank, &mut shared)
                .unwrap();
                assert!(
                    shared[..n as usize]
                        .iter()
                        .zip(&separate[n as usize..])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(shared[n as usize], 789.);
                assert_eq!(shared.last(), Some(&789.));
                assert!(
                    Op::InPlaceConv {
                        data: src,
                        scratch: src,
                        chw,
                        params
                    }
                    .execute(&bank, &mut shared)
                    .is_err()
                );
            }
        }
    }
}
