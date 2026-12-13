use nomi::{
    Error,
    attention::{ProjectedHead, QUERY_TILE, Shape},
    conv::{PlaneExecutor, PlaneJob, SerialPlanes},
};

struct Reversed;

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
