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
