use nomi::{
    Error,
    attention::{ProjectedHead, QUERY_TILE, Shape},
    conv::{PlaneExecutor, PlaneJob, SerialPlanes},
};

struct Reversed;

#[cfg(feature = "attention-probe")]
#[test]
fn replay_uses_the_requested_layout_or_fails_before_writing() {
    use nomi::attention::{AttentionPlan, ScoreOrder};
    let head = ProjectedHead {
        queries: 2,
        keys: 3,
        depth: 1,
        channels: 1,
        tile: 2,
        q_stride: 3,
        k_stride: 4,
        out_stride: 3,
    };
    let mut plan = AttentionPlan {
        head,
        order: ScoreOrder::QueryMajor,
    };
    let mut q = [-1., 2., 99.];
    let kv: [&[f32]; 2] = [&[0., 0., 0., 123.], &[3., 6., 9.]];
    let mut scratch = [0.; 19];
    assert_eq!(plan.scratch_elements(), Ok(18));
    assert_eq!(
        plan.run_in_place(kv, &mut q, &mut scratch[..17], 1., &Reversed),
        Err(Error::ScratchTooSmall { required: 18 }),
    );
    assert_eq!(
        plan.run_in_place(kv, &mut q[..2], &mut scratch, 1., &SerialPlanes),
        Err(Error::Length),
    );
    assert_eq!(q, [-1., 2., 99.]);
    plan.run_in_place(kv, &mut q, &mut scratch, 1., &Reversed)
        .unwrap();
    assert_eq!(q, [6., 6., 99.]);
    assert_eq!(scratch[18], 0.);
    plan.order = ScoreOrder::KeyMajor;
    assert_eq!(plan.scratch_elements(), Err(Error::InvalidShape));
    assert_eq!(
        plan.run_in_place(kv, &mut q, &mut scratch, 1., &Reversed),
        Err(Error::InvalidShape),
    );
    plan.head.tile = usize::MAX;
    assert_eq!(plan.scratch_elements(), Err(Error::SizeOverflow));
}

impl PlaneExecutor for Reversed {
    fn for_each(
        &self,
        output: &mut [f32],
        plane: usize,
        _: usize,
        checkpoint: &mut dyn FnMut(),
        job: &PlaneJob<'_>,
    ) {
        for (i, dst) in output.chunks_exact_mut(plane).enumerate().rev() {
            checkpoint();
            job(i, dst);
        }
    }
}

#[test]
fn the_first_padding_slot_carries_only_the_current_rows_denominator() {
    let queries = 7;
    let q = [-31., -1., -0., 0.25, 1., 2., 1e4];
    for keys in 1..=8 {
        let v: Vec<_> = (0..keys).map(|i| i as f32 - 2.).collect();
        for scale in [
            0.,
            -0.125,
            0.125,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
        ] {
            let mut expected = [0.; 7];
            Shape {
                heads: 1,
                queries,
                keys,
                depth: 1,
                channels: 1,
            }
            .run(
                [&q, &v, &v],
                &mut expected,
                &mut vec![0.; QUERY_TILE * keys],
                scale,
                || {},
            )
            .unwrap();
            for k_stride in [keys, keys + 1, keys + 6] {
                let h = ProjectedHead {
                    queries,
                    keys,
                    depth: 1,
                    channels: 1,
                    q_stride: queries,
                    k_stride,
                    out_stride: queries,
                    tile: 3,
                };
                let mut k = v.clone();
                k.resize(k_stride, f32::NAN);
                let mut output = [f32::NAN; 7];
                let mut scratch = vec![f32::NAN; h.scratch_elements().unwrap()];
                h.run([&q, &k, &v], &mut output, &mut scratch, scale, &Reversed)
                    .unwrap();
                for (x, y) in output.into_iter().zip(expected) {
                    assert!(
                        x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                        "{x} vs {y} at {keys} keys, stride {k_stride}, scale {scale}"
                    );
                }
            }
        }
    }
}

#[test]
fn strided_projection_matches_true_rectangular_attention_and_preserves_output_padding() {
    let mut state = 31u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 8) as f32 / 16777216. - 0.5) * 2.
    };
    for (queries, keys, tile) in [
        (1, 1, 8),
        (5, 3, 2),
        (4, 4, 4),
        (17, 23, 16),
        (48, 64, 48),
        (49, 66, 48),
        (113, 37, 56),
    ] {
        let h = ProjectedHead {
            queries,
            keys,
            tile,
            depth: 13,
            channels: 11,
            q_stride: queries + 3,
            k_stride: keys.next_multiple_of(8),
            out_stride: queries + 2,
        };
        let mut padded = |channels: usize, n: usize, stride: usize| {
            let mut data = vec![f32::NAN; channels * stride];
            let mut compact = Vec::new();
            for row in data.chunks_exact_mut(stride) {
                for x in &mut row[..n] {
                    *x = sample();
                    compact.push(*x);
                }
            }
            (data, compact)
        };
        let (q, cq) = padded(h.depth, queries, h.q_stride);
        let (k, ck) = padded(h.depth, keys, h.k_stride);
        let (v, _) = padded(h.channels, keys, keys);
        let mut expected = vec![0.; h.channels * queries];
        Shape {
            heads: 1,
            queries,
            keys,
            depth: h.depth,
            channels: h.channels,
        }
        .run(
            [&cq, &ck, &v],
            &mut expected,
            &mut vec![0.; QUERY_TILE * keys],
            0.3,
            || {},
        )
        .unwrap();
        let required = h.scratch_elements().unwrap();
        let mut scratch = vec![f32::NAN; required];
        let mut output = vec![123.5; h.channels * h.out_stride];
        for executor in [&SerialPlanes as &dyn PlaneExecutor, &Reversed] {
            scratch.fill(f32::NAN);
            output.fill(123.5);
            h.run([&q, &k, &v], &mut output, &mut scratch, 0.3, executor)
                .unwrap();
            for (a, b) in output
                .chunks_exact(h.out_stride)
                .zip(expected.chunks_exact(queries))
            {
                assert!(
                    a[..queries]
                        .iter()
                        .zip(b)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
                assert!(a[queries..].iter().all(|&x| x == 123.5));
            }
        }
        assert_eq!(
            h.run(
                [&q, &k, &v],
                &mut output,
                &mut scratch[1..],
                0.3,
                &SerialPlanes
            ),
            Err(Error::ScratchTooSmall { required })
        );
        assert_eq!(
            h.run(
                [&q, &k[1..], &v],
                &mut output,
                &mut scratch,
                0.3,
                &SerialPlanes
            ),
            Err(Error::Length)
        );
        assert_eq!(
            (ProjectedHead { tile: 0, ..h }).scratch_elements(),
            Err(Error::InvalidShape)
        );
        assert_eq!(
            (ProjectedHead { out_stride: 0, ..h }).scratch_elements(),
            Err(Error::InvalidShape)
        );
        assert_eq!(
            (ProjectedHead {
                k_stride: usize::MAX,
                ..h
            })
            .scratch_elements(),
            Err(Error::SizeOverflow)
        );
    }
}

#[test]
fn in_place_attention_validates_layout_and_capacity_before_writing_queries() {
    let head = ProjectedHead {
        queries: 5,
        keys: 7,
        depth: 3,
        channels: 3,
        q_stride: 8,
        k_stride: 7,
        out_stride: 8,
        tile: 2,
    };
    let mut q = [4.25; 24];
    let keys = [1.; 21];
    let required = head.scratch_elements().unwrap();
    let mut scratch = vec![0.; required];
    for h in [
        ProjectedHead { depth: 2, ..head },
        ProjectedHead {
            out_stride: 7,
            ..head
        },
    ] {
        assert_eq!(
            h.run_in_place([&keys; 2], &mut q, &mut scratch, 1., &Reversed),
            Err(Error::InvalidShape)
        );
    }
    assert_eq!(
        head.run_in_place([&keys; 2], &mut q[1..], &mut scratch, 1., &Reversed),
        Err(Error::Length)
    );
    assert_eq!(
        head.run_in_place([&keys; 2], &mut q, &mut scratch[1..], 1., &Reversed),
        Err(Error::ScratchTooSmall { required })
    );
    assert_eq!(q, [4.25; 24]);
}
