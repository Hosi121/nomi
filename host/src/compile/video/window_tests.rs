use crate::compile::Mode;
use crate::compile::test_model::{node, pack, value};
use crate::onnx::{Attr, Graph, Tensor};
use nomi::{Error, conv::SerialPlanes, graph::Model};

const PIXELS: usize = 5 * 7;

fn stem_pack<const T: usize>() -> Vec<u8> {
    let attr = |name: &str, ints: &[i64]| Attr {
        name: name.into(),
        ints: ints.to_vec(),
        ..Default::default()
    };
    let mut conv = node("Conv", &["x", "w", "b"], &["c"]);
    conv.attrs = vec![attr("pads", &[1; 6]), attr("strides", &[1, 2, 2])];
    let relu = node("Relu", &["c"], &["r"]);
    let mut pool = node("MaxPool", &["r"], &["y"]);
    pool.attrs = vec![
        attr("kernel_shape", &[3; 3]),
        attr("strides", &[2; 3]),
        attr("pads", &[1; 6]),
    ];
    let g = Graph {
        inputs: vec![value("x", &[1, 2, T as i64, 5, 7])],
        outputs: vec![value("y", &[1, 3, T.div_ceil(2) as i64, 2, 2])],
        nodes: vec![conv, relu, pool],
        initializers: vec![
            Tensor {
                name: "w".into(),
                dims: vec![3, 2, 3, 3, 3],
                dtype: 1,
                floats: (0..162)
                    .map(|i| ((i * 11 % 19) as f32 - 9.) / 11.)
                    .collect(),
                ..Default::default()
            },
            Tensor {
                name: "b".into(),
                dims: vec![3],
                dtype: 1,
                floats: vec![-0.5, 0.25, 1.],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    pack(&g, Mode::StreamInput).unwrap()
}

fn fill<const T: usize>(start: u64, seed: u64, offset: usize, dst: &mut [f32]) {
    let channel = offset / (T * PIXELS);
    let absolute = start + (offset / PIXELS % T) as u64;
    assert_eq!(offset % PIXELS, 0);
    assert_eq!(dst.len(), PIXELS);
    for (p, v) in dst.iter_mut().enumerate() {
        let i = (absolute % 251 + 29 * channel as u64 + p as u64 + seed) % 251;
        *v = ((i * i * 37 % 251) as f32 - 123.) / 17.;
    }
}

#[test]
fn windows_match_full_for_each_hop_budget_reset_and_retry() {
    check_windows::<4>();
    check_windows::<7>();
    check_windows::<16>();
}

fn check_windows<const T: usize>() {
    let bytes = stem_pack::<T>();
    let model = Model::load(&bytes).unwrap();
    let output = model.output(0).unwrap();
    let mut arena = vec![0.; model.arena_elements()];
    let mut baseline = arena.clone();
    assert!(model.video_cache_elements(0).is_err());
    assert!(model.video_cache_elements(T - 2).is_err());
    for k in 1..=T - 3 {
        let capacity = model.video_cache_elements(k).unwrap();
        assert_eq!(capacity, k * 3 * 2 * 2);
        let mut cache = vec![f32::NAN; capacity];
        assert!(model.video_windows(k, &mut cache[..capacity - 1]).is_err());
        let mut windows = model.video_windows(k, &mut cache).unwrap();
        let mut seed = 0;
        for (step, start) in [
            0,
            1,
            3,
            8,
            38,
            16,
            16,
            17,
            18,
            19,
            u64::MAX - (T as u64 - 1),
        ]
        .into_iter()
        .enumerate()
        {
            if step == 8 {
                windows.reset();
                seed += 47;
            }
            if step == 9 {
                let failed = windows.run(
                    start,
                    &mut arena,
                    |o, dst| {
                        if o == (2 * T - 1) * PIXELS {
                            return Err(Error::ReadFailed);
                        }
                        fill::<T>(start, seed, o, dst);
                        Ok(())
                    },
                    || {},
                    || {},
                    &SerialPlanes,
                );
                assert_eq!(failed, Err(Error::ReadFailed));
            }
            model
                .run_from_reader(
                    &mut baseline,
                    |o, dst| {
                        fill::<T>(start, seed, o, dst);
                        Ok(())
                    },
                    || {},
                    || {},
                )
                .unwrap();
            let mut planes = 0;
            let mut ops = 0;
            windows
                .run(
                    start,
                    &mut arena,
                    |o, dst| {
                        planes += 1;
                        fill::<T>(start, seed, o, dst);
                        Ok(())
                    },
                    || ops += 1,
                    || {},
                    &SerialPlanes,
                )
                .unwrap();
            assert_eq!(ops, 1);
            if T == 16 && step == 1 && k == 13 {
                assert_eq!(planes, 5 * 2);
            }
            if T == 16 && step == 1 && k == 4 {
                assert_eq!(planes, 14 * 2);
            }
            if [0, 4, 5, 6, 8, 9, 10].contains(&step) {
                assert_eq!(planes, T * 2);
            }
            for (a, b) in output
                .read(&arena)
                .unwrap()
                .iter()
                .zip(output.read(&baseline).unwrap())
            {
                assert_eq!(a.to_bits(), b.to_bits(), "capacity {k}, start {start}");
            }
        }
        assert_eq!(
            windows.run(
                u64::MAX - (T as u64 - 2),
                &mut arena,
                |_, _| unreachable!(),
                || {},
                || {},
                &SerialPlanes
            ),
            Err(Error::SizeOverflow)
        );
    }
}
