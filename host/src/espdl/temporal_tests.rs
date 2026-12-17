use super::reader::{Attr, Graph, Node, Tensor};
use super::test_graph::{graph, node, run};
use super::{PlanMode, compile_graph, shape};
use nomi::qgraph::Model;

#[test]
fn mask_projection_and_layer_norm_tile_across_views_without_repeating_rows() {
    use nomi::qgraph::Op;
    let mut g = graph(
        &[1, 43, 16],
        vec![
            node("Mul", &["x", "mask"], "masked", &[]),
            node("Reshape", &["masked", "flat"], "frames", &[]),
            node(
                "Gemm",
                &["frames", "w"],
                "project",
                &[("activation", Attr::Text("Linear".into()))],
            ),
            node("Reshape", &["project", "batch"], "sequence", &[]),
            node(
                "LayerNormalization",
                &["sequence", "gain", "bias"],
                "norm",
                &[("axis", Attr::Int(-1)), ("epsilon", Attr::Float(1e-5))],
            ),
        ],
        &["norm", "x"],
    );
    let flat: Vec<_> = [43i64, 16].into_iter().flat_map(i64::to_le_bytes).collect();
    let batch: Vec<_> = [1i64, 43, 16]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let weights: Vec<_> = (0..256).map(|i| ((i * 7 + i / 5) % 17 - 8) as u8).collect();
    let mask: Vec<_> = (0..43).map(|i| [64, 0, 17, 192, 128][i % 5]).collect();
    for (name, dims, dtype, exponent, raw) in [
        ("flat", vec![2], 7, 0, flat.as_slice()),
        ("batch", vec![3], 7, 0, batch.as_slice()),
        ("w", vec![1, 1, 16, 16], 3, -5, weights.as_slice()),
        ("mask", vec![43, 1], 3, -6, mask.as_slice()),
        ("gain", vec![16], 3, 0, &[13; 16]),
        ("bias", vec![16], 3, 0, &[1; 16]),
    ] {
        g.constants.insert(
            name.into(),
            Tensor {
                dims,
                dtype,
                exp: vec![exponent],
                raw,
            },
        );
    }
    let input: Vec<_> = (0..43 * 16).map(|i| (i * 19 + i / 11) as i8).collect();
    let widths = |model: &Model<'_>| {
        model
            .operations()
            .filter_map(|op| match op.unwrap() {
                Op::Conv { hwc, .. } => Some(hwc[1]),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    for chip in ["s3", "p4"] {
        let bytes = compile_graph(
            g.clone(),
            chip,
            PlanMode::Budget(2 * 43 * 16 + 2 * 9 * 16),
            None,
        )
        .unwrap();
        let tiled = Model::load(&bytes).unwrap();
        assert_eq!(widths(&tiled), [9, 9, 9, 9, 7]);
        let actual = run(&tiled, &input);
        assert_ne!(actual[0], input);
        assert_eq!(actual[1], input);
        for visible in ["masked", "frames", "project", "sequence"] {
            let mut exported = g.clone();
            exported.outputs.push(visible.into());
            let bytes = compile_graph(exported, chip, PlanMode::Full, None).unwrap();
            let full = Model::load(&bytes).unwrap();
            assert_eq!(widths(&full), [43]);
            assert!(tiled.arena_bytes() < full.arena_bytes());
            assert_eq!(run(&full, &input)[0], actual[0]);
        }
    }
}

#[test]
fn replay_only_private_proposals_under_a_tight_budget() {
    use nomi::qgraph::{Op, detector::DetectorOp};
    let linear = |x, w, y| {
        node(
            "Gemm",
            &[x, w],
            y,
            &[("activation", Attr::Text("Linear".into()))],
        )
    };
    let mut g = graph(
        &[1, 43, 32],
        vec![
            node("Mul", &["x", "mask"], "masked", &[]),
            linear("masked", "w", "project"),
            node(
                "LayerNormalization",
                &["project", "gain", "bias"],
                "norm",
                &[("axis", Attr::Int(-1)), ("epsilon", Attr::Float(1e-5))],
            ),
            linear("norm", "classifier", "scores"),
            node(
                "ProposalIndices",
                &["scores"],
                "ids",
                &[("topk", Attr::Int(7))],
            ),
            node(
                "ProposalGather",
                &["ids", "norm"],
                "selected",
                &[("anchor", Attr::Int(0))],
            ),
        ],
        &["selected", "x"],
    );
    g.vals.get_mut("ids").unwrap().dtype = 6;
    let weights: Vec<_> = (0..1024)
        .map(|i| ((i * 7 + i / 5) % 17 - 8) as u8)
        .collect();
    let mask: Vec<_> = (0..43).map(|i| [64, 0, 17, 192, 128][i % 5]).collect();
    for (name, dims, exp, raw) in [
        ("w", vec![1, 1, 32, 32], -5, weights.as_slice()),
        ("classifier", vec![1, 1, 32, 16], -4, &weights[..512]),
        ("mask", vec![43, 1], -6, mask.as_slice()),
        ("gain", vec![32], 0, &[13; 32]),
        ("bias", vec![32], 0, &[1; 32]),
    ] {
        g.constants.insert(
            name.into(),
            Tensor {
                dims,
                dtype: 3,
                exp: vec![exp],
                raw,
            },
        );
    }
    let input: Vec<_> = (0..43 * 32).map(|i| (i * 19 + i / 11) as i8).collect();
    let gathers = |m: &Model<'_>| {
        m.operations()
            .filter(|op| matches!(op, Ok(Op::Detector(DetectorOp::Gather { .. }))))
            .count()
    };
    for chip in ["s3", "p4"] {
        for (dtype, exp) in [(3, 1), (5, -7)] {
            let output = g.vals.get_mut("selected").unwrap();
            output.dtype = dtype;
            output.exp = exp;
            let original = compile_graph(g.clone(), chip, PlanMode::Small, None).unwrap();
            let regular = Model::load(&original).unwrap();
            assert_eq!(gathers(&regular), 1);
            let expected = run(&regular, &input);
            assert_ne!(expected[0][..32], expected[0][64..96]);
            let limit = 3120;
            assert!(regular.arena_bytes() > limit as usize);
            let bytes = compile_graph(g.clone(), chip, PlanMode::Budget(limit), None).unwrap();
            let compact = Model::load(&bytes).unwrap();
            assert_eq!(gathers(&compact), 2);
            assert!(compact.arena_bytes() <= limit as usize);
            assert_eq!(run(&compact, &input), expected);
            for name in ["norm", "scores"] {
                let mut visible = g.clone();
                visible.outputs.push(name.into());
                assert!(compile_graph(visible, chip, PlanMode::Budget(limit), None).is_err());
            }
        }
    }
}

#[test]
fn private_frame_classifier_needs_only_the_output_when_each_row_covers_its_input() {
    let (frames, ic, oc) = (4, 16, 66);
    for (dtype, width, ww) in [(3, 1, 1), (5, 2, 2), (5, 2, 1)] {
        let mut g = graph(
            &[1, frames, ic],
            vec![
                node("Add", &["x", "offset"], "shift", &[]),
                node("Add", &["shift", "offset"], "features", &[]),
                node(
                    "Gemm",
                    &["features", "w"],
                    "project",
                    &[("activation", Attr::Text("Linear".into()))],
                ),
                node("Add", &["project", "bias"], "scores", &[]),
            ],
            &["scores"],
        );
        if width == 2 {
            for v in g.vals.values_mut() {
                v.dtype = dtype;
            }
            for n in &mut g.nodes {
                n.attrs
                    .insert("quant_type".into(), Attr::Text("S16".into()));
            }
        }
        let weights: Vec<_> = (0..ic * oc * ww)
            .map(|i| if i % ww == 0 { (i % 13) as u8 } else { 0 })
            .collect();
        let offset = vec![1; ic * width];
        let bias: Vec<_> = (0..oc * width).map(|i| (i * 5 + 101) as u8).collect();
        for (name, dims, dtype, exp, raw) in [
            (
                "w",
                vec![1, 1, ic, oc],
                if ww == 1 { 3 } else { 5 },
                -5,
                &weights,
            ),
            ("offset", vec![ic], dtype, 0, &offset),
            ("bias", vec![oc], dtype, 0, &bias),
        ] {
            g.constants.insert(
                name.into(),
                Tensor {
                    dims,
                    dtype,
                    exp: vec![exp],
                    raw,
                },
            );
        }
        let input: Vec<_> = (0..frames * ic * width)
            .map(|i| (i * 37 + i / 5) as i8)
            .collect();
        let cap = (frames * oc * width) as u32;
        let full = compile_graph(g.clone(), "p4", PlanMode::Full, None).unwrap();
        let full = Model::load(&full).unwrap();
        assert!(full.arena_bytes() > cap as usize);
        let packed = compile_graph(g.clone(), "p4", PlanMode::Budget(cap), None).unwrap();
        let model = Model::load(&packed).unwrap();
        assert_eq!(model.arena_bytes(), cap as usize);
        assert_eq!(
            model
                .operations()
                .filter(|op| op.as_ref().unwrap().expands_prefix())
                .count(),
            1
        );
        let reference = run(&full, &input);
        assert_ne!(
            reference[0][..oc * width],
            reference[0][oc * width..2 * oc * width]
        );
        assert_eq!(run(&model, &input), reference);
        assert!(compile_graph(g.clone(), "p4", PlanMode::Budget(cap - 1), None).is_err());
        g.outputs.push("features".into());
        assert!(compile_graph(g, "p4", PlanMode::Budget(cap), None).is_err());
    }
}

fn pool() -> Node {
    node(
        "AveragePool",
        &["x"],
        "a",
        &[
            ("kernel_shape", Attr::Ints(vec![3])),
            ("strides", Attr::Ints(vec![1])),
            ("pads", Attr::Ints(vec![2, 0])),
        ],
    )
}

fn classifier<'a>() -> Graph<'a> {
    let mut g = graph(
        &[1, 6, 2],
        vec![
            pool(),
            node(
                "Transpose",
                &["a"],
                "t",
                &[("perm", Attr::Ints(vec![0, 2, 1]))],
            ),
            node("Slice", &["t", "first", "last", "axis", "step"], "y", &[]),
        ],
        &["y"],
    );
    const SLICES: [(&str, &[u8]); 4] = [
        ("first", &(-3i64).to_le_bytes()),
        ("last", &i64::MAX.to_le_bytes()),
        ("axis", &(-1i64).to_le_bytes()),
        ("step", &1i64.to_le_bytes()),
    ];
    for (key, raw) in SLICES {
        g.constants.insert(
            key.into(),
            Tensor {
                dims: vec![1],
                dtype: 7,
                exp: vec![],
                raw,
            },
        );
    }
    g
}

#[test]
fn causal_average_and_negative_slice_follow_the_actual_frame_count() {
    let input = [3, -3, 6, -6, 9, -9, 12, -12, 15, -15, 18, -18];
    let all = [1, -1, 3, -3, 6, -6, 9, -9, 12, -12, 15, -15];
    for chip in ["s3", "p4"] {
        for mode in [PlanMode::Full, PlanMode::Small] {
            for exposed in [false, true] {
                let mut g = classifier();
                if exposed {
                    g.outputs.push("a".into());
                }
                let blob = compile_graph(g, chip, mode, None).unwrap();
                let model = Model::load(&blob).unwrap();
                let output = run(&model, &input);
                assert_eq!(output[0], [9, 12, 15, -9, -12, -15]);
                if exposed {
                    assert_eq!(output[1], all);
                }
            }
        }
    }
}

#[test]
fn slice_uses_leading_axes_and_unit_steps_only_when_omitted() {
    for args in [3, 4, 5] {
        let mut g = classifier();
        if args == 3 {
            // Default axis 0 over a tensor with more than one batch.
            g.nodes.drain(..2);
            g.vals.get_mut("x").unwrap().dims = vec![6, 2];
            g.nodes[0].ins[0] = "x".into();
        }
        g.nodes.last_mut().unwrap().ins.truncate(args);
        let blob = compile_graph(g, "p4", PlanMode::Full, None).unwrap();
        let model = Model::load(&blob).unwrap();
        let input = [3, -3, 6, -6, 9, -9, 12, -12, 15, -15, 18, -18];
        let out = run(&model, &input);
        if args == 3 {
            assert_eq!(out[0], input[6..]);
        } else {
            assert_eq!(out[0], [9, 12, 15, -9, -12, -15]);
        }
    }
    let mut g = classifier();
    g.nodes.last_mut().unwrap().ins[4] = "t".into();
    assert!(compile_graph(g, "s3", PlanMode::Full, None).is_err());
}

#[test]
fn invalid_time_geometry_and_slice_bounds_fail_during_import() {
    assert_eq!(shape::slice_bound(i64::MIN, 23), 0);
    assert_eq!(shape::slice_bound(i64::MAX, 23), 23);
    assert_eq!(shape::slice_bound(-2, 23), 21);
    for (key, value) in [
        ("ceil_mode", Attr::Int(1)),
        ("dilations", Attr::Ints(vec![2])),
        ("pads", Attr::Ints(vec![-1, 0])),
        ("strides", Attr::Ints(vec![0])),
    ] {
        let mut g = classifier();
        g.nodes[0].attrs.insert(key.into(), value);
        assert!(compile_graph(g, "s3", PlanMode::Full, None).is_err());
    }
    for (key, raw) in [
        ("step", (-1i64).to_le_bytes()),
        ("first", 6i64.to_le_bytes()),
        ("last", (-3i64).to_le_bytes()),
    ] {
        let mut g = classifier();
        g.constants.get_mut(key).unwrap().raw = &raw;
        assert!(compile_graph(g, "p4", PlanMode::Full, None).is_err());
    }
    let mut g = classifier();
    let repeat = |n: i64| n.to_le_bytes().repeat(2);
    let data = [repeat(-3), repeat(6), repeat(2), repeat(1)];
    for (key, raw) in ["first", "last", "axis", "step"].into_iter().zip(&data) {
        let v = g.constants.get_mut(key).unwrap();
        v.dims = vec![2];
        v.raw = raw;
    }
    assert!(compile_graph(g, "p4", PlanMode::Full, None).is_err());
}

#[test]
fn dilated_depthwise_convolution_keeps_taps_and_channel_order() {
    use nomi::qgraph::Op;
    for (frames, dilation, channels, fast) in [
        (10, 2, 16, true),
        (11, 2, 32, true),
        (12, 3, 32, true),
        (13, 3, 16, true),
        (11, 2, 17, false),
        (14, 5, 16, false),
    ] {
        let operator = node(
            "Conv",
            &["x", "w"],
            "y",
            &[
                ("group", Attr::Int(channels as i64)),
                ("activation", Attr::Text("Linear".into())),
                ("kernel_shape", Attr::Ints(vec![3])),
                ("strides", Attr::Ints(vec![1])),
                ("dilations", Attr::Ints(vec![dilation as i64])),
                ("pads", Attr::Ints(vec![0, 0])),
            ],
        );
        let weights = |ch: usize, tap: usize| ((ch * 3 + tap * 2) % 9) as i32 - 4;
        let mut raw = Vec::new();
        for base in (0..channels).step_by(16) {
            for tap in 0..3 {
                for ch in base..(base + 16).min(channels) {
                    raw.push(weights(ch, tap) as u8);
                }
            }
        }
        let input: Vec<_> = (0..frames * channels)
            .map(|i| (i * 59 % 255) as u8 as i8)
            .collect();
        let expected: Vec<i8> = (0..(frames - 2 * dilation) * channels)
            .map(|i| {
                (0..3)
                    .map(|t| {
                        i32::from(input[i + t * dilation * channels]) * weights(i % channels, t)
                    })
                    .sum::<i32>()
                    .clamp(-128, 127) as i8
            })
            .collect();
        for chip in ["s3", "p4"] {
            let mut g = graph(&[1, frames, channels], vec![operator.clone()], &["y"]);
            g.constants.insert(
                "w".into(),
                Tensor {
                    dims: vec![3, channels, 1],
                    raw: &raw,
                    dtype: 3,
                    exp: vec![0],
                },
            );
            let pack = compile_graph(g, chip, PlanMode::Full, None).unwrap();
            let model = Model::load(&pack).unwrap();
            assert_eq!(
                matches!(model.operations().next().unwrap().unwrap(), Op::Conv { .. }),
                fast
            );
            assert_eq!(run(&model, &input)[0], expected);
        }
    }
}

#[test]
fn suffix_demand_keeps_the_largest_branch_and_public_outputs() {
    use nomi::qgraph::Op;
    for (exposed, width) in [(None, 5), (Some("a"), 8), (Some("t"), 8)] {
        let mut g = classifier();
        g.nodes.insert(1, node("Add", &["x", "a"], "b", &[]));
        g.nodes[2].ins[0] = "b".into();
        g.vals.insert("b".into(), g.vals["a"].clone());
        if let Some(output) = exposed {
            g.outputs.push(output.into());
        }
        let pack = compile_graph(g, "s3", PlanMode::Full, None).unwrap();
        let model = Model::load(&pack).unwrap();
        let result = run(&model, &[3, -3, 6, -6, 9, -9, 12, -12, 15, -15, 18, -18]);
        assert_eq!(result[0], [21, 27, 33, -21, -27, -33]);
        assert_eq!(model.input_bytes(), 12);
        assert!(
            model
                .operations()
                .any(|op| matches!(op.unwrap(),Op::AveragePool{hwc,..} if hwc==[1,width,2]))
        );
        match exposed {
            Some("a") => assert_eq!(result[1], [1, -1, 3, -3, 6, -6, 9, -9, 12, -12, 15, -15]),
            Some("t") => assert_eq!(
                result[1],
                [4, 9, 15, 21, 27, 33, -4, -9, -15, -21, -27, -33]
            ),
            _ => (),
        }
    }
}

#[test]
fn interior_slice_and_short_prefix_keep_the_causal_padding() {
    for (start, end, expected) in [
        (1i64, 3i64, &[3i8, 6, -3, -6][..]),
        (1, i64::MAX, &[3, 6, 9, 12, 15, -3, -6, -9, -12, -15][..]),
    ] {
        let bounds = [start.to_le_bytes(), end.to_le_bytes()];
        let mut g = classifier();
        g.constants.get_mut("first").unwrap().raw = &bounds[0];
        g.constants.get_mut("last").unwrap().raw = &bounds[1];
        let blob = compile_graph(g, "p4", PlanMode::Full, None).unwrap();
        let model = Model::load(&blob).unwrap();
        assert_eq!(
            run(&model, &[3, -3, 6, -6, 9, -9, 12, -12, 15, -15, 18, -18])[0],
            expected
        );
    }
}

fn cache(input: &str, output: &str, window: i64) -> Node {
    node(
        "StreamingCache",
        &[input],
        output,
        &[
            ("frame_axis", Attr::Int(1)),
            ("window_size", Attr::Int(window)),
        ],
    )
}

#[test]
fn temporal_caches_survive_arena_reuse_and_reset_independently() {
    for mode in [PlanMode::Full, PlanMode::Small] {
        for frames in [1, 3, 5] {
            for width in [1, 2] {
                let mut g = graph(
                    &[1, frames, 2],
                    vec![cache("x", "a", 4), cache("a", "b", 3)],
                    &["b"],
                );
                if width == 2 {
                    for v in g.vals.values_mut() {
                        v.dtype = 5;
                    }
                    for n in &mut g.nodes {
                        n.attrs
                            .insert("quant_type".into(), Attr::Text("S16".into()));
                    }
                }
                g.nodes[1].attrs.insert("frame_axis".into(), Attr::Int(-2));
                let mut blob = compile_graph(g, "s3", mode, None).unwrap();
                let model = Model::load(&blob).unwrap();
                assert!(model.is_stateful());
                let mut slots = vec![nomi::qgraph::Op::EMPTY; model.operation_count().unwrap()];
                let prepared = model.prepare(&mut slots).unwrap();
                assert!(prepared.is_stateful());
                assert!(!model.streams_input());
                assert_eq!(model.input_bytes() as usize, frames * 2 * width);
                let output = model.output(0).unwrap().0;
                let mut arenas = [
                    vec![81; model.arena_bytes()],
                    vec![-94; model.arena_bytes()],
                ];
                assert!(model.reset_state(&mut arenas[0][1..]).is_err());
                let mut histories = [vec![0; 6 * width], vec![0; 6 * width]];
                let mut prefixes = [vec![0; 4 * width], vec![0; 4 * width]];
                for t in 0..10 {
                    for (j, arena) in arenas.iter_mut().enumerate() {
                        // Share one decoded plan across histories, and resume
                        // either history with the original mapping.
                        let model = if t % 3 == 1 { &model } else { &prepared };
                        let x: Vec<i8> = (0..frames * 2 * width)
                            .map(|i| (t * 31 + i + j * 41) as i8)
                            .collect();
                        model.input_mut(arena).unwrap().copy_from_slice(&x);
                        if t == 0 || (j == 1 && t == 6) {
                            model.reset_state(arena).unwrap();
                            histories[j].fill(0);
                            prefixes[j].fill(0);
                            assert_eq!(model.input_mut(arena).unwrap(), x);
                        }
                        let a = [histories[j].as_slice(), x.as_slice()].concat();
                        let b = [prefixes[j].as_slice(), a.as_slice()].concat();
                        model.run(arena).unwrap();
                        assert_eq!(output.read(arena).unwrap(), b);
                        histories[j].copy_from_slice(&a[x.len()..]);
                        prefixes[j].copy_from_slice(&b[a.len()..]);
                    }
                }
                // The wire marker prevents stateful graphs being timed as
                // independent inferences by an old or mismatched reader.
                blob[36] &= !(nomi::qgraph::STATEFUL as u8);
                assert!(Model::load(&blob).unwrap().run(&mut arenas[0]).is_err());
            }
        }
    }
}

#[test]
fn temporal_cache_rejects_incompatible_layouts_and_quantization() {
    for (key, bad) in [
        ("window_size", 0),
        ("window_size", -1),
        ("window_size", i64::MAX),
        ("frame_axis", 0),
        ("frame_axis", 2),
    ] {
        let mut g = graph(&[1, 3, 16], vec![cache("x", "y", 4)], &["y"]);
        g.nodes[0].attrs.insert(key.into(), Attr::Int(bad));
        assert!(compile_graph(g, "s3", PlanMode::Full, None).is_err());
    }
    for dims in [vec![2, 3, 4], vec![1, 1, 3, 4], vec![1, 3, 16]] {
        let mut g = graph(&dims, vec![cache("x", "y", 3)], &["y"]);
        if dims == [1, 3, 16] {
            g.vals.get_mut("y").unwrap().exp = 1;
        }
        assert!(compile_graph(g, "p4", PlanMode::Full, None).is_err());
    }
}

#[test]
fn sigmoid_products_keep_both_quantization_steps_and_public_intermediates() {
    use nomi::qgraph::Op;
    let inputs: Vec<_> = (-128i8..=127).collect();
    // Deliberately include non-monotone, negative and odd table entries:
    // evaluating a floating swish in place of this table is not equivalent.
    let table: Vec<_> = (0..=255u8)
        .map(|i| i.wrapping_mul(71).wrapping_add(31))
        .collect();
    for (chip, rounding) in [
        ("s3", nomi::quant::Rounding::HalfUp),
        ("p4", nomi::quant::Rounding::HalfEven),
    ] {
        let expected: Vec<_> = inputs
            .iter()
            .zip(&table)
            .map(|(&x, &y)| rounding.to_i8(f32::from(x) * f32::from(y as i8) / 64.))
            .collect();
        for inputs_order in [["x", "a"], ["a", "x"]] {
            for expose in [false, true] {
                let mut g = graph(
                    &[1, 16, 16],
                    vec![
                        node(
                            "Sigmoid",
                            &["x"],
                            "a",
                            &[("lut", Attr::Text("table".into()))],
                        ),
                        node("Mul", &inputs_order, "y", &[]),
                    ],
                    &["y"],
                );
                g.vals.get_mut("a").unwrap().exp = -6;
                g.constants.insert(
                    "table".into(),
                    Tensor {
                        dims: vec![256],
                        dtype: 3,
                        exp: vec![-6],
                        raw: &table,
                    },
                );
                if expose {
                    g.outputs.push("a".into());
                }
                let blob = compile_graph(g, chip, PlanMode::Full, None).unwrap();
                let model = Model::load(&blob).unwrap();
                let out = run(&model, &inputs);
                assert_eq!(out[0], expected);
                assert_eq!(model.operations().count(), if expose { 2 } else { 1 });
                assert!(matches!(
                    model.operations().next().unwrap().unwrap(),
                    Op::Lut { .. }
                ));
                if expose {
                    assert_eq!(bytemuck::cast_slice::<i8, u8>(&out[1]), table);
                }
            }
        }
    }
}
