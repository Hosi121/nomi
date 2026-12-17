use super::reader::{Attr, Graph, Tensor};
use super::test_graph::{graph, node, run};
use super::{PlanMode, compile_graph};
use nomi::qgraph::Model;

fn panel_shapes(tokens: i64) -> (Vec<u8>, Vec<u8>) {
    let sizes = |dims: &[i64]| dims.iter().flat_map(|n| n.to_le_bytes()).collect();
    (
        sizes(&[1, 2, tokens, tokens / 16, 16]),
        sizes(&[1, 2, tokens, tokens]),
    )
}

fn panel_graph<'a>(tokens: usize, split: &'a [u8], flat: &'a [u8], normalize: bool) -> Graph<'a> {
    let transpose = |x, y| {
        node(
            "Transpose",
            &[x],
            y,
            &[("perm", Attr::Ints(vec![0, 1, 3, 2]))],
        )
    };
    let matmul = |x, b, y, layout: &str| {
        node(
            "MatMul",
            &[x, b],
            y,
            &[
                ("activation", Attr::Text("Linear".into())),
                ("input1_layout", Attr::Text(layout.into())),
            ],
        )
    };

    let mut nodes = vec![transpose("x", "q"), matmul("q", "x", "scores", "native_kn")];
    if normalize {
        nodes.extend([
            node("Mul", &["scores", "scale"], "scaled", &[]),
            node("Softmax", &["scaled"], "p", &[("axis", Attr::Int(-1))]),
            node("QuantizeLinear", &["p"], "prob", &[]),
        ]);
    }
    nodes.extend([
        transpose(if normalize { "prob" } else { "scores" }, "t"),
        node("Reshape", &["t", "s"], "split", &[]),
        node(
            "Transpose",
            &["split"],
            "packed",
            &[("perm", Attr::Ints(vec![0, 1, -2, -3, -1]))],
        ),
        node("Reshape", &["packed", "f"], "w", &[]),
        matmul("x", "w", "y", "packed"),
    ]);
    let mut g = graph(&[1, 2, 16, tokens], nodes, &["y"]);
    for (name, raw) in [("s", split), ("f", flat)] {
        g.constants.insert(
            name.into(),
            Tensor {
                dtype: 7,
                dims: vec![raw.len() / 8],
                exp: vec![0],
                raw,
            },
        );
    }
    for v in g.vals.values_mut() {
        v.exp = -6;
    }
    if normalize {
        g.constants.insert(
            "scale".into(),
            Tensor {
                dtype: 3,
                dims: vec![1],
                exp: vec![-2],
                raw: &[3],
            },
        );
        for name in ["x", "q", "scores", "scaled", "y"] {
            g.vals.get_mut(name).unwrap().exp = -3;
        }
    }
    g
}

#[test]
fn transposed_matrix_panels_preserve_each_head_and_observable_views() {
    use nomi::qgraph::Op;
    let (split, flat) = panel_shapes(128);
    let mut g = panel_graph(128, &split, &flat, false);
    let input: Vec<_> = (0..4096)
        .map(|i| ((i * 13 + i / 3 + i / 17) % 39 - 19) as i8)
        .collect();
    for chip in ["s3", "p4"] {
        let has_panel = |model: &Model<'_>| {
            model.operations().any(|op| {
                matches!(
                    op,
                    Ok(Op::Copy {
                        dims: [1, _, 8, 128, 16],
                        read: [_, _, _, 1, 128],
                        ..
                    })
                )
            })
        };
        let bytes = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
        let full = Model::load(&bytes).unwrap();
        assert!(has_panel(&full));
        let result = run(&full, &input);
        assert_ne!(result[0][..2048], result[0][2048..]);
        let bytes = compile_graph(g.clone(), chip, PlanMode::Budget(48 * 1024), None).unwrap();
        let tiled = Model::load(&bytes).unwrap();
        assert!(has_panel(&tiled));
        assert!(tiled.arena_bytes() < full.arena_bytes());
        assert_eq!(run(&tiled, &input), result);
        for name in ["t", "split", "packed"] {
            let mut exported = g.clone();
            exported.outputs.push(name.into());
            let bytes = compile_graph(exported, chip, PlanMode::Full, None).unwrap();
            let explicit = Model::load(&bytes).unwrap();
            assert!(!has_panel(&explicit));
            assert_eq!(run(&explicit, &input)[0], result[0]);
        }
    }
    g.vals.get_mut("split").unwrap().exp -= 1;
    assert!(compile_graph(g, "p4", PlanMode::Full, None).is_err());
}

#[test]
fn query_panels_preserve_softmax_rows_and_a_short_last_panel() {
    use nomi::qgraph::Op;
    // Two heads, each with three groups of 32 queries and a tail of 16.
    let (split, flat) = panel_shapes(112);
    let g = panel_graph(112, &split, &flat, true);
    let input: Vec<_> = (0..3584)
        .map(|i| ((i * 13 + i / 3 + i / 17) % 39 - 19) as i8)
        .collect();
    for chip in ["s3", "p4"] {
        let full = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
        let expected = run(&Model::load(&full).unwrap(), &input);
        assert_ne!(expected[0][..1792], expected[0][1792..]);
        let limit = 28 * 1024;
        let mut visible = g.clone();
        visible.outputs.push("prob".into());
        assert!(compile_graph(visible, chip, PlanMode::Budget(limit), None).is_err());
        let bytes = compile_graph(g.clone(), chip, PlanMode::Budget(limit), None).unwrap();
        let model = Model::load(&bytes).unwrap();
        assert!(model.arena_bytes() <= limit as usize);
        let rows: Vec<_> = model
            .operations()
            .filter_map(|op| match op.unwrap() {
                Op::MatMul {
                    m, n: 112, k: 16, ..
                } => Some(m),
                _ => None,
            })
            .collect();
        assert_eq!(rows, [32, 32, 32, 16, 32, 32, 32, 16]);
        assert_eq!(run(&model, &input), expected);
    }
}

#[test]
fn nearest_concat_can_feed_multiple_private_projections_with_a_channel_tail() {
    use nomi::qgraph::Op;
    let sizes: Vec<u8> = [1i64, 16, 6, 10]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let input: Vec<_> = (0..6 * 10 * 16).map(|i| (i * 13 + i / 21) as i8).collect();
    let weights: Vec<u8> = (0..2 * 32 * 65)
        .map(|i| ((i * 7 + i / 5) % 15 - 7) as u8)
        .collect();
    let conv = |w, y| {
        node(
            "Conv",
            &["cat", w],
            y,
            &[
                ("group", Attr::Int(1)),
                ("activation", Attr::Text("Linear".into())),
                ("kernel_shape", Attr::Ints(vec![1; 2])),
                ("strides", Attr::Ints(vec![1; 2])),
                ("pads", Attr::Ints(vec![0; 4])),
            ],
        )
    };
    for parts in [["up", "x"], ["x", "up"]] {
        let mut g = graph(
            &[1, 6, 10, 16],
            vec![
                node(
                    "MaxPool",
                    &["x"],
                    "low",
                    &[
                        ("kernel_shape", Attr::Ints(vec![2, 2])),
                        ("strides", Attr::Ints(vec![2, 2])),
                    ],
                ),
                node(
                    "Resize",
                    &["low", "", "", "sizes"],
                    "up",
                    &[
                        ("mode", Attr::Text("nearest".into())),
                        ("nearest_mode", Attr::Text("floor".into())),
                        (
                            "coordinate_transformation_mode",
                            Attr::Text("asymmetric".into()),
                        ),
                    ],
                ),
                node("Concat", &parts, "cat", &[("axis", Attr::Int(3))]),
                conv("w", "a"),
                conv("v", "b"),
            ],
            &["a", "b"],
        );
        g.constants.insert(
            "sizes".into(),
            Tensor {
                dtype: 7,
                dims: vec![4],
                exp: vec![0],
                raw: &sizes,
            },
        );
        for (name, raw) in ["w", "v"].into_iter().zip(weights.chunks_exact(32 * 65)) {
            g.constants.insert(
                name.into(),
                Tensor {
                    dtype: 3,
                    dims: vec![1, 1, 32, 65],
                    exp: vec![-6],
                    raw,
                },
            );
        }
        let mut exported = g.clone();
        exported.outputs.push("cat".into());
        for chip in ["s3", "p4"] {
            let full = compile_graph(exported.clone(), chip, PlanMode::Full, None).unwrap();
            let full = Model::load(&full).unwrap();
            assert!(
                full.operations()
                    .all(|op| !matches!(op.unwrap(), Op::JoinedPointwise { .. }))
            );
            let joined = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
            let joined = Model::load(&joined).unwrap();
            assert_eq!(
                joined
                    .operations()
                    .filter(|op| matches!(
                        op,
                        Ok(Op::JoinedPointwise {
                            upsample: 1 | 2,
                            ..
                        })
                    ))
                    .count(),
                2
            );
            let expected = run(&full, &input);
            assert_ne!(expected[0], expected[1]);
            assert_eq!(run(&joined, &input), expected[..2]);
            // Both 3900-byte outputs must fit alongside the final input
            // rows. Exercise both positions of the half-resolution arm.
            let packed =
                compile_graph(g.clone(), chip, PlanMode::StreamBudget(8352), None).unwrap();
            let banded = Model::load(&packed).unwrap();
            assert!(banded.arena_bytes() <= 8352 && banded.streams_input());
            let mut arena = vec![-51; banded.arena_bytes()];
            let mut partial = false;
            banded
                .run_from_reader(&mut arena, |start, dst| {
                    partial |= dst.len() < input.len();
                    dst.copy_from_slice(&input[start..][..dst.len()]);
                    Ok(())
                })
                .unwrap();
            assert!(partial);
            for (i, output) in expected[..2].iter().enumerate() {
                assert_eq!(banded.output(i).unwrap().0.read(&arena).unwrap(), output);
            }
        }
    }
}

#[test]
fn row_bands_keep_mixed_byte_pitches_and_fixed_padding_on_odd_images() {
    use nomi::qgraph::{Op, wide::WideOp};
    let weights: Vec<_> = (0..9 * 8 * 16)
        .flat_map(|i| (((i * 11 + i / 5) % 67 - 32) as i16).to_le_bytes())
        .collect();
    let input: Vec<_> = (0..33 * 7 * 8).map(|i| (i * 19 + i / 13) as i8).collect();
    for (stride, budget) in [(1, 5696), (2, 3024)] {
        let mut g = graph(
            &[1, 33, 7, 8],
            vec![
                node("RequantizeLinear", &["x"], "a", &[]),
                node(
                    "Conv",
                    &["a", "w"],
                    "b",
                    &[
                        ("group", Attr::Int(1)),
                        ("activation", Attr::Text("Linear".into())),
                        ("kernel_shape", Attr::Ints(vec![3; 2])),
                        ("strides", Attr::Ints(vec![stride; 2])),
                        ("pads", Attr::Ints(vec![1; 4])),
                    ],
                ),
                node("RequantizeLinear", &["b"], "y", &[]),
            ],
            &["y"],
        );
        for (i, name) in ["a", "b"].into_iter().enumerate() {
            g.vals.get_mut(name).unwrap().dtype = 5;
            g.nodes[i]
                .attrs
                .insert("quant_type".into(), Attr::Text("S16".into()));
        }
        g.constants.insert(
            "w".into(),
            Tensor {
                dtype: 5,
                dims: vec![3, 3, 8, 16],
                exp: vec![-8],
                raw: &weights,
            },
        );
        for chip in ["s3", "p4"] {
            let full = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
            let limited = compile_graph(g.clone(), chip, PlanMode::Budget(budget), None).unwrap();
            let model = Model::load(&limited).unwrap();
            assert!(model.arena_bytes() <= budget as usize);
            assert!(
                model
                    .operations()
                    .filter(|op| matches!(op, Ok(Op::Wide(WideOp::PackedConv3x3 { .. }))))
                    .count()
                    > 1
            );
            let expected = run(&Model::load(&full).unwrap(), &input);
            assert!(expected[0].windows(2).any(|p| p[0] != p[1]));
            assert_eq!(run(&model, &input), expected);
        }
    }
}

#[test]
fn row_bands_keep_prelu_period_and_relink_both_matmul_operands() {
    use nomi::qgraph::Op;
    let slopes: Vec<_> = (1..=64).collect();
    let weights: Vec<_> = (0..64 * 16).map(|i| (i * 23 + i / 5) as u8).collect();
    let mut g = graph(
        &[1, 32, 16, 16],
        vec![
            node(
                "Concat",
                &["x", "x", "x", "x"],
                "wide",
                &[("axis", Attr::Int(3))],
            ),
            node("PRelu", &["wide", "alpha"], "activated", &[]),
            node(
                "Conv",
                &["activated", "w"],
                "thin",
                &[
                    ("group", Attr::Int(1)),
                    ("activation", Attr::Text("Linear".into())),
                    ("kernel_shape", Attr::Ints(vec![1; 2])),
                    ("strides", Attr::Ints(vec![1; 2])),
                    ("pads", Attr::Ints(vec![0; 4])),
                ],
            ),
            node(
                "MatMul",
                &["thin", "thin"],
                "y",
                &[
                    ("activation", Attr::Text("Linear".into())),
                    ("input1_layout", Attr::Text("native_kn".into())),
                ],
            ),
        ],
        &["y"],
    );
    g.constants.insert(
        "alpha".into(),
        Tensor {
            dtype: 3,
            dims: vec![64],
            exp: vec![-6],
            raw: &slopes,
        },
    );
    g.constants.insert(
        "w".into(),
        Tensor {
            dtype: 3,
            dims: vec![1, 1, 64, 16],
            exp: vec![-10],
            raw: &weights,
        },
    );
    g.vals.get_mut("y").unwrap().exp = 7;
    let input: Vec<_> = (0..32 * 16 * 16).map(|i| (i * 37 + i / 37) as i8).collect();
    for chip in ["s3", "p4"] {
        let full = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
        let limited = compile_graph(g.clone(), chip, PlanMode::Budget(20_480), None).unwrap();
        let model = Model::load(&limited).unwrap();
        assert!(model.arena_bytes() <= 20_480);
        assert!(
            model
                .operations()
                .filter(|op| matches!(op, Ok(Op::PRelu { .. })))
                .count()
                > 1
        );
        assert!(matches!(
            model.operations().last().unwrap().unwrap(),
            Op::MatMul {
                m: 16,
                k: 16,
                n: 16,
                ..
            }
        ));
        let expected = run(&Model::load(&full).unwrap(), &input);
        assert!(expected[0].windows(2).any(|p| p[0] != p[1]));
        assert_eq!(run(&model, &input), expected);
    }
}

#[test]
fn row_bands_decline_unsupported_scales_and_non_channel_joins() {
    let sizes: Vec<_> = [1i64, 4, 96, 32]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let resize = node(
        "Resize",
        &["x", "", "", "sizes"],
        "t",
        &[
            ("mode", Attr::Text("linear".into())),
            (
                "coordinate_transformation_mode",
                Attr::Text("half_pixel".into()),
            ),
        ],
    );
    let stack = node("Concat", &["x", "x", "x"], "t", &[("axis", Attr::Int(1))]);
    for op in [resize, stack] {
        let make = || {
            let mut g = graph(
                &[1, 32, 32, 4],
                vec![op.clone(), node("Relu", &["t"], "y", &[])],
                &["y"],
            );
            g.constants.insert(
                "sizes".into(),
                Tensor {
                    dtype: 7,
                    dims: vec![4],
                    exp: vec![0],
                    raw: &sizes,
                },
            );
            g
        };
        let ordinary = compile_graph(make(), "s3", PlanMode::Small, None).unwrap();
        assert!(Model::load(&ordinary).unwrap().arena_bytes() > 20_000);
        let err = compile_graph(make(), "s3", PlanMode::Budget(20_000), None).unwrap_err();
        assert!(err.to_string().contains("no supported band plan"));
    }
}

#[test]
fn streamed_bands_fit_below_the_input_and_merge_shared_halos() {
    let weights: Vec<_> = (0..9 * 8 * 32).map(|i| (i * 29 + i / 3) as u8).collect();
    let input: Vec<_> = (0..65 * 16 * 8).map(|i| (i * 41 + i / 7) as i8).collect();
    let conv = |x, w, y| {
        node(
            "Conv",
            &[x, w],
            y,
            &[
                ("group", Attr::Int(1)),
                ("activation", Attr::Text("Linear".into())),
                ("kernel_shape", Attr::Ints(vec![3; 2])),
                ("strides", Attr::Ints(vec![2; 2])),
                ("pads", Attr::Ints(vec![1; 4])),
            ],
        )
    };
    let mut g = graph(
        &[1, 65, 16, 8],
        vec![
            conv("x", "up", "wide"),
            conv("wide", "down", "a"),
            conv("x", "up", "other"),
            conv("other", "down", "b"),
            node("Add", &["a", "b"], "y", &[]),
        ],
        &["y"],
    );
    for (name, ic, oc) in [("up", 8, 32), ("down", 32, 8)] {
        g.constants.insert(
            name.into(),
            Tensor {
                dtype: 3,
                dims: vec![3, 3, ic, oc],
                exp: vec![-9],
                raw: &weights,
            },
        );
    }
    for chip in ["s3", "p4"] {
        let full = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
        let expected = run(&Model::load(&full).unwrap(), &input);
        let limit = 4128;
        assert!(compile_graph(g.clone(), chip, PlanMode::Budget(limit), None).is_err());
        assert!(compile_graph(g.clone(), chip, PlanMode::StreamBudget(512), None).is_err());
        let bytes = compile_graph(g.clone(), chip, PlanMode::StreamBudget(limit), None).unwrap();
        let m = Model::load(&bytes).unwrap();
        assert!(m.streams_input());
        assert_eq!(m.input_bytes() as usize, input.len());
        assert!(m.arena_bytes() <= limit as usize);
        let mut arena = vec![87; m.arena_bytes()];
        assert!(m.run(&mut arena).is_err());
        let mut reads = Vec::new();
        m.run_from_reader(&mut arena, |start, dst| {
            assert_eq!(start % 128, 0);
            assert_eq!(dst.len() % 128, 0);
            reads.push(start..start + dst.len());
            dst.copy_from_slice(&input[reads.last().unwrap().clone()]);
            Ok(())
        })
        .unwrap();
        assert!(reads.len() > 1);
        assert_eq!(reads[0].start, 0);
        assert_eq!(reads.last().unwrap().end, input.len());
        assert!(
            reads
                .windows(2)
                .any(|p| p[0].start < p[1].start && p[0].end > p[1].start)
        );
        assert!(expected[0].windows(2).any(|p| p[0] != p[1]));
        assert_eq!(m.output(0).unwrap().0.read(&arena).unwrap(), expected[0]);
    }
}

#[test]
fn budget_keeps_a_narrow_intermediate_instead_of_replaying_its_convolution() {
    use nomi::qgraph::Op;
    let weights: Vec<_> = (0..9 * 32 * 4).map(|i| (i * 29 + i / 3) as u8).collect();
    let input: Vec<_> = (0..32 * 16 * 4).map(|i| (i * 41 + i / 7) as i8).collect();
    let conv = |x, w, y| {
        node(
            "Conv",
            &[x, w],
            y,
            &[
                ("group", Attr::Int(1)),
                ("activation", Attr::Text("Linear".into())),
                ("kernel_shape", Attr::Ints(vec![3; 2])),
                ("strides", Attr::Ints(vec![1; 2])),
                ("pads", Attr::Ints(vec![1; 4])),
            ],
        )
    };
    let mut g = graph(
        &[1, 32, 16, 4],
        vec![
            conv("x", "w0", "wide"),
            conv("wide", "w1", "thin"),
            conv("thin", "w2", "y"),
        ],
        &["y"],
    );
    for (name, ic, oc) in [("w0", 4, 32), ("w1", 32, 4), ("w2", 4, 4)] {
        g.constants.insert(
            name.into(),
            Tensor {
                dtype: 3,
                dims: vec![3, 3, ic, oc],
                exp: vec![-9],
                raw: &weights[..9 * ic * oc],
            },
        );
    }
    for chip in ["s3", "p4"] {
        let full = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
        let budget = compile_graph(g.clone(), chip, PlanMode::Budget(9216), None).unwrap();
        let limited = Model::load(&budget).unwrap();
        assert!(limited.arena_bytes() <= 9216);
        // The 16 KiB expansion must be split. The final filter should
        // read the complete 2 KiB reduction once, including its borders.
        assert!(matches!(
            limited.operations().last().unwrap().unwrap(),
            Op::AlignedConv {
                hwc: [32, 16, 4],
                ..
            } | Op::Conv {
                hwc: [32, 16, 4],
                ..
            }
        ));
        assert_eq!(
            run(&limited, &input),
            run(&Model::load(&full).unwrap(), &input)
        );
    }
}

#[test]
fn row_bands_preserve_residuals_resize_phases_and_multiple_outputs() {
    use nomi::qgraph::Op;
    let conv = |x, w, y| {
        node(
            "Conv",
            &[x, w],
            y,
            &[
                ("group", Attr::Int(1)),
                ("activation", Attr::Text("Linear".into())),
                ("kernel_shape", Attr::Ints(vec![3, 3])),
                ("strides", Attr::Ints(vec![1, 1])),
                ("pads", Attr::Ints(vec![1; 4])),
            ],
        )
    };
    let weights: Vec<_> = (0..9 * 8 * 8)
        .map(|i| ((i * 7 + i / 9) % 11 - 5) as u8)
        .collect();
    let input: Vec<_> = (0..98 * 10 * 8).map(|i| (i * 83 + i / 7) as i8).collect();
    let sizes: Vec<_> = [1i64, 8, 98, 10]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let make = || {
        let mut g = graph(
            &[1, 98, 10, 8],
            vec![
                conv("x", "w", "a"),
                node("Add", &["x", "a"], "sum", &[]),
                node(
                    "MaxPool",
                    &["sum"],
                    "low",
                    &[
                        ("kernel_shape", Attr::Ints(vec![2, 2])),
                        ("strides", Attr::Ints(vec![2, 2])),
                    ],
                ),
                node(
                    "Resize",
                    &["low", "", "", "sizes"],
                    "up",
                    &[
                        ("mode", Attr::Text("linear".into())),
                        (
                            "coordinate_transformation_mode",
                            Attr::Text("half_pixel".into()),
                        ),
                    ],
                ),
                node(
                    "Concat",
                    &["up", "a", "sum"],
                    "cat",
                    &[("axis", Attr::Int(3))],
                ),
                conv("cat", "v", "y"),
            ],
            &["low", "y"],
        );
        for (key, ic, oc) in [("w", 8, 8), ("v", 24, 1)] {
            g.constants.insert(
                key.into(),
                Tensor {
                    dtype: 3,
                    dims: vec![3, 3, ic, oc],
                    exp: vec![-6],
                    raw: &weights[..9 * ic * oc],
                },
            );
        }
        g.constants.insert(
            "sizes".into(),
            Tensor {
                dtype: 7,
                dims: vec![4],
                exp: vec![0],
                raw: &sizes,
            },
        );
        g
    };
    for chip in ["s3", "p4"] {
        let baseline = compile_graph(make(), chip, PlanMode::Small, None).unwrap();
        let normal = Model::load(&baseline).unwrap();
        let size = normal.arena_bytes() as u32;
        assert_eq!(
            compile_graph(make(), chip, PlanMode::Budget(size), None).unwrap(),
            baseline
        );
        let expected = run(&normal, &input);
        assert!(expected.iter().all(|v| v.windows(2).any(|p| p[0] != p[1])));
        for limit in [17_000, 22_000] {
            assert!(limit < size);
            let bytes = compile_graph(make(), chip, PlanMode::Budget(limit), None).unwrap();
            let model = Model::load(&bytes).unwrap();
            assert!(model.arena_bytes() <= limit as usize);
            assert!(model.operations().any(|op| matches!(
                op.unwrap(),
                Op::Conv { pad: [0, 1], .. } | Op::AlignedConv { pad: [0, 1], .. }
            )));
            if limit == 22_000 {
                // The two roots both need a. At this budget enough rows
                // can survive the pooling branch to avoid a second full pass.
                let produced: u32 = model
                    .operations()
                    .map(|op| match op.unwrap() {
                        Op::Conv {
                            dst,
                            hwc: [_, _, 8],
                            ..
                        }
                        | Op::AlignedConv {
                            dst,
                            hwc: [_, _, 8],
                            ..
                        } => dst.len,
                        _ => 0,
                    })
                    .sum();
                assert!((98 * 10 * 8..2 * 98 * 10 * 8).contains(&produced));
            }
            assert_eq!(run(&model, &input), expected);
        }
        let mut exported = make();
        exported.outputs.push("cat".into());
        assert!(compile_graph(exported, chip, PlanMode::Budget(17_000), None).is_err());
        assert!(compile_graph(make(), chip, PlanMode::Budget(1), None).is_err());
    }
}

fn dilated<'a>(h: usize, w: usize, dy: i64, dx: i64, weights: &'a [u8]) -> Graph<'a> {
    let op = node(
        "Conv",
        &["x", "w"],
        "y",
        &[
            ("activation", Attr::Text("Linear".into())),
            ("group", Attr::Int(1)),
            ("kernel_shape", Attr::Ints(vec![3, 3])),
            ("strides", Attr::Ints(vec![1, 1])),
            ("dilations", Attr::Ints(vec![dy, dx])),
            ("pads", Attr::Ints(vec![dy, dx, dy, dx])),
        ],
    );
    let mut g = graph(&[1, h, w, 2], vec![op], &["y"]);
    g.constants.insert(
        "w".into(),
        Tensor {
            dtype: 3,
            dims: vec![3, 3, 2, 3],
            exp: vec![0],
            raw: weights,
        },
    );
    g
}

#[test]
fn phase_grids_preserve_dilated_taps_across_edges_and_uneven_residues() {
    // ESP-DL stores these tail filters one complete kernel at a time.
    let weights: Vec<_> = (0..54).map(|i| ((i * 7 + i / 2) % 11 - 5) as u8).collect();
    for (h, w, dy, dx) in [
        (10, 10, 8, 8),
        (15, 19, 2, 3),
        (12, 16, 3, 4),
        (1, 7, 1, 2),
        (5, 1, 3, 1),
        (2, 3, 5, 7),
        (1, 1, 4, 4),
    ] {
        let input: Vec<_> = (0..h * w * 2)
            .map(|i| ((i * 23 + i / 8) % 53) as i8 - 26)
            .collect();
        let mut expected = Vec::new();
        for y in 0..h {
            for x in 0..w {
                for filter in weights.chunks_exact(18) {
                    let mut sum = 0i32;
                    for (tap, &value) in filter.iter().enumerate() {
                        let row = y as i64 + (tap as i64 / 6 - 1) * dy;
                        let col = x as i64 + ((tap as i64 / 2) % 3 - 1) * dx;
                        if (row as usize) < h && (col as usize) < w {
                            let pos = (row as usize * w + col as usize) * 2 + tap % 2;
                            sum += i32::from(input[pos]) * i32::from(value as i8);
                        }
                    }
                    expected.push(sum.clamp(-128, 127) as i8);
                }
            }
        }
        for chip in ["s3", "p4"] {
            let pack =
                compile_graph(dilated(h, w, dy, dx, &weights), chip, PlanMode::Full, None).unwrap();
            let output = run(&Model::load(&pack).unwrap(), &input);
            assert_eq!(output[0], expected, "{chip}: {h}x{w} dilation {dy}x{dx}");
        }
    }
}

#[test]
fn phase_grids_reject_unsupported_geometry() {
    for (attr, values) in [
        ("strides", vec![1, 2]),
        ("dilations", vec![0, 2]),
        ("dilations", vec![2]),
        ("pads", vec![1, 2, 1, 2]),
        ("pads", vec![2, 2, 2, 1]),
    ] {
        let mut g = dilated(8, 7, 2, 2, &[1; 54]);
        g.nodes[0].attrs.insert(attr.into(), Attr::Ints(values));
        assert!(compile_graph(g, "p4", PlanMode::Full, None).is_err());
    }
}

fn pool(size: usize, ceil: Option<Attr>) -> Graph<'static> {
    let mut op = node(
        "MaxPool",
        &["x"],
        "y",
        &[
            ("kernel_shape", Attr::Ints(vec![3, 3])),
            ("strides", Attr::Ints(vec![2, 2])),
        ],
    );
    if let Some(value) = ceil {
        op.attrs.insert("ceil_mode".into(), value);
    }
    graph(&[1, size, size, 1], vec![op], &["y"])
}

#[test]
fn max_pool_defaults_to_floor_and_keeps_aligned_ceil_windows() {
    let compile = |g| compile_graph(g, "s3", PlanMode::Full, None);
    let plain = compile(pool(5, None)).unwrap();
    let input: Vec<_> = (-25..0).collect();
    assert_eq!(
        run(&Model::load(&plain).unwrap(), &input)[0],
        [-13, -11, -3, -1]
    );
    for mode in [0, 1] {
        assert_eq!(compile(pool(5, Some(Attr::Int(mode)))).unwrap(), plain);
    }
    for invalid in [Attr::Float(0.), Attr::Int(2), Attr::Int(-1)] {
        assert!(compile(pool(5, Some(invalid))).is_err());
    }
    assert!(compile(pool(6, Some(Attr::Int(1)))).is_err());
}

#[test]
fn signed_relu_rescales_every_code_with_the_target_rounding_rule() {
    let input: Vec<_> = (i8::MIN..=i8::MAX).collect();
    for chip in ["s3", "p4"] {
        for exp in [-1, 0, 1] {
            let mut g = graph(
                &[1, 16, 16, 1],
                vec![node("Relu", &["x"], "y", &[])],
                &["y"],
            );
            g.vals.get_mut("y").unwrap().exp = exp;
            let pack = compile_graph(g, chip, PlanMode::Full, None).unwrap();
            let out = run(&Model::load(&pack).unwrap(), &input);
            for (&v, &y) in input.iter().zip(&out[0]) {
                let scaled = f32::from(v.max(0)) * 2f32.powi(-exp);
                let expected = if chip == "s3" {
                    scaled.round()
                } else {
                    scaled.round_ties_even()
                };
                assert_eq!(y, expected as i8);
            }
        }
    }
}

#[test]
fn leaky_relu_uses_the_exported_table_and_rejects_missing_codes() {
    let table: Vec<u8> = (i8::MIN..=i8::MAX).map(|v| v.max(v / 7) as u8).collect();
    let input: Vec<_> = (i8::MIN..=i8::MAX).collect();
    for len in [255, 256] {
        let mut g = graph(
            &[1, 16, 16, 1],
            vec![node(
                "LeakyRelu",
                &["x"],
                "y",
                &[("lut", Attr::Text("t".into()))],
            )],
            &["y"],
        );
        g.constants.insert(
            "t".into(),
            Tensor {
                dtype: 3,
                dims: vec![len],
                exp: vec![0],
                raw: &table[..len],
            },
        );
        let pack = compile_graph(g, "p4", PlanMode::Full, None);
        if len < 256 {
            assert!(pack.is_err());
        } else {
            let pack = pack.unwrap();
            let out = run(&Model::load(&pack).unwrap(), &input);
            assert!(
                out[0]
                    .iter()
                    .zip(&table)
                    .all(|(&y, &expected)| y as u8 == expected)
            );
        }
    }
}

#[test]
fn linear_resize_accepts_the_exported_half_pixel_modes_without_antialiasing() {
    let sizes: Vec<u8> = [1i64, 1, 4, 4]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let compile = |mode: &str, aa: Option<Attr>| {
        let mut op = node(
            "Resize",
            &["x", "", "", "size"],
            "y",
            &[
                ("mode", Attr::Text("linear".into())),
                ("coordinate_transformation_mode", Attr::Text(mode.into())),
            ],
        );
        if let Some(value) = aa {
            op.attrs.insert("antialias".into(), value);
        }
        let mut g = graph(&[1, 2, 2, 1], vec![op], &["y"]);
        g.constants.insert(
            "size".into(),
            Tensor {
                dtype: 7,
                dims: vec![4],
                exp: vec![0],
                raw: &sizes,
            },
        );
        compile_graph(g, "s3", PlanMode::Full, None)
    };
    let base = compile("half_pixel", Some(Attr::Int(0))).unwrap();
    for mode in ["half_pixel", "pytorch_half_pixel"] {
        assert_eq!(compile(mode, None).unwrap(), base);
        assert!(compile(mode, Some(Attr::Int(1))).is_err());
    }
    assert!(compile("align_corners", None).is_err());
    assert_eq!(
        run(&Model::load(&base).unwrap(), &[0, 16, 32, 48])[0],
        [0, 4, 12, 16, 8, 12, 20, 24, 24, 28, 36, 40, 32, 36, 44, 48]
    );
}

#[test]
fn image_stems_preserve_the_final_eight_filters_in_a_partial_vector() {
    use nomi::qgraph::Op;
    for ic in [1usize, 3] {
        let taps = 9 * ic;
        // ESP-DL interleaves complete blocks by tap, then stores the last
        // eight filters individually. Exercise both parts with signed data.
        let weight = |tap: usize, ch: usize| ((tap * 3 + ch * 5 + ch / 6) % 11) as i8 - 5;
        let mut raw = Vec::new();
        for tap in 0..taps {
            raw.extend((0..16).map(|ch| weight(tap, ch) as u8));
        }
        for ch in 16..24 {
            raw.extend((0..taps).map(|tap| weight(tap, ch) as u8));
        }
        let input: Vec<_> = (0..taps).map(|i| (i % 7) as i8 - 3).collect();
        let expected: Vec<_> = (0..24)
            .map(|ch| {
                input
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| i32::from(x) * i32::from(weight(i, ch)))
                    .sum::<i32>()
                    .clamp(-128, 127) as i8
            })
            .collect();
        let op = node(
            "Conv",
            &["x", "w"],
            "y",
            &[
                ("group", Attr::Int(1)),
                ("activation", Attr::Text("Linear".into())),
                ("kernel_shape", Attr::Ints(vec![3; 2])),
                ("strides", Attr::Ints(vec![1; 2])),
                ("pads", Attr::Ints(vec![0; 4])),
            ],
        );
        let mut g = graph(&[1, 3, 3, ic], vec![op], &["y"]);
        g.constants.insert(
            "w".into(),
            Tensor {
                dtype: 3,
                dims: vec![3, 3, ic, 24],
                exp: vec![0],
                raw: &raw,
            },
        );
        for chip in ["s3", "p4"] {
            let pack = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
            let model = Model::load(&pack).unwrap();
            assert!(matches!(
                model.operations().next().unwrap().unwrap(),
                Op::AlignedConv { .. }
            ));
            assert_eq!(run(&model, &input)[0], expected);
        }
    }
}

#[test]
fn narrow_pointwise_masks_keep_their_output_width_and_single_scores_stay_compact() {
    use nomi::qgraph::Op;
    for (ic, oc, w, aligned) in [
        (64, 1, 1, false),
        (128, 1, 1, false),
        (127, 1, 1, true),
        (128, 1, 16, true),
        (240, 2, 16, true),
        (256, 1, 17, true),
        (256, 2, 1, false),
        (608, 2, 32, false),
    ] {
        let filter: Vec<_> = (0..ic * oc).map(|k| ((k * 7 + k / 2) % 9) as u8).collect();
        let input: Vec<_> = (0..ic * w).map(|i| (i % 17) as i8 - 8).collect();
        for chip in ["s3", "p4"] {
            let proj = node(
                "Conv",
                &["x", "w"],
                "y",
                &[
                    ("group", Attr::Int(1)),
                    ("activation", Attr::Text("Linear".into())),
                    ("kernel_shape", Attr::Ints(vec![1; 2])),
                    ("strides", Attr::Ints(vec![1; 2])),
                    ("pads", Attr::Ints(vec![0; 4])),
                ],
            );
            let mut g = graph(&[1, 1, w, ic], vec![proj], &["y"]);
            g.constants.insert(
                "w".into(),
                Tensor {
                    dtype: 3,
                    dims: vec![1, 1, ic, oc],
                    exp: vec![0],
                    raw: &filter,
                },
            );
            let pack = compile_graph(g, chip, PlanMode::Full, None).unwrap();
            let model = Model::load(&pack).unwrap();
            assert_eq!(
                matches!(
                    model.operations().next().unwrap().unwrap(),
                    Op::AlignedConv { .. }
                ),
                aligned
            );
            let output = run(&model, &input);
            let mut expected = Vec::new();
            for x in input.chunks_exact(ic) {
                for weights in filter.chunks_exact(ic) {
                    let sum: i32 = x
                        .iter()
                        .zip(weights)
                        .map(|(&a, &b)| i32::from(a) * i32::from(b))
                        .sum();
                    expected.push(sum.clamp(-128, 127) as i8);
                }
            }
            assert_eq!(output[0], expected);
        }
    }
}

#[test]
fn classifier_padding_survives_the_channel_reduction_and_preserves_other_users() {
    use nomi::qgraph::Op;
    for (channels, expose) in [(31, false), (56, true), (1000, false)] {
        let nodes = vec![
            node("Relu", &["x"], "r", &[]),
            node("Concat", &["x", "r"], "c", &[("axis", Attr::Int(3))]),
            node(
                "Conv",
                &["c", "w"],
                "z",
                &[
                    ("group", Attr::Int(1)),
                    ("activation", Attr::Text("Relu".into())),
                    ("kernel_shape", Attr::Ints(vec![1; 2])),
                    ("strides", Attr::Ints(vec![1; 2])),
                    ("pads", Attr::Ints(vec![0; 4])),
                ],
            ),
            node("GlobalAveragePool", &["z"], "y", &[]),
        ];
        let weights: Vec<_> = (0..32 * channels)
            .map(|i| ((i * 3 + i / 9) % 13) as u8)
            .collect();
        let input: Vec<_> = (0..6 * 16).map(|i| (i * 7 % 23) as i8 - 15).collect();
        for chip in ["s3", "p4"] {
            let compile = |mode| {
                let outputs: &[_] = if expose { &["z", "y"] } else { &["y"] };
                let mut g = graph(&[1, 2, 3, 16], nodes.clone(), outputs);
                g.constants.insert(
                    "w".into(),
                    Tensor {
                        dtype: 3,
                        dims: vec![1, 1, 32, channels],
                        exp: vec![-3],
                        raw: &weights,
                    },
                );
                compile_graph(g, chip, mode, None).unwrap()
            };
            let (full, small) = (compile(PlanMode::Full), compile(PlanMode::Small));
            let (full, small) = (Model::load(&full).unwrap(), Model::load(&small).unwrap());
            let outputs = run(&full, &input);
            assert_eq!(outputs, run(&small, &input));
            assert_eq!(outputs.last().unwrap().len(), channels);
            assert!(full.operations().any(|op| matches!(op.unwrap(),
                Op::GlobalAverage { dst, .. } if dst.len as usize == channels.next_multiple_of(16))));
        }
    }
}

#[test]
fn private_channel_padding_preserves_fanout_and_crosses_the_last_filter_block() {
    use nomi::qgraph::Op;
    for (ic, c, oc) in [(24, 58, 116), (16, 37, 17), (64, 116, 64), (16, 232, 48)] {
        let conv = |x: &str, w: &str, b: &str, y: &str, k: i64, group: i64| {
            node(
                "Conv",
                &[x, w, b],
                y,
                &[
                    ("group", Attr::Int(group)),
                    ("activation", Attr::Text("Linear".into())),
                    ("kernel_shape", Attr::Ints(vec![k; 2])),
                    ("strides", Attr::Ints(vec![1, 1])),
                    ("pads", Attr::Ints(vec![k / 2; 4])),
                ],
            )
        };
        let nodes = vec![
            conv("x", "w", "b", "p", 1, 1),
            node("LeakyRelu", &["p"], "a", &[("lut", Attr::Text("t".into()))]),
            conv("a", "f", "d", "z", 3, c as i64),
            conv("z", "v", "q", "y", 1, 1),
        ];
        let bytes = |n| {
            (0..n)
                .map(|i| ((i * 17 + 3) % 13) as i8 - 6)
                .collect::<Vec<_>>()
        };
        let weights = [bytes(ic * c), bytes(c * 9), bytes(c * oc)];
        let bias: Vec<u8> = (0..c.max(oc))
            .flat_map(|i| (i as i32 - 50).to_le_bytes())
            .collect();
        let table: Vec<_> = (i8::MIN..=i8::MAX)
            .map(|v| v.max(v / 4).saturating_add(1) as u8)
            .collect();
        let input = bytes(5 * 6 * ic);
        for chip in ["s3", "p4"] {
            let compile = |mode| {
                let mut g = graph(&[1, 5, 6, ic], nodes.clone(), &["a", "y", "z"]);
                for (i, (w, b, dims, count)) in [
                    ("w", "b", vec![1, 1, ic, c], c),
                    ("f", "d", vec![3, 3, c, 1], c),
                    ("v", "q", vec![1, 1, c, oc], oc),
                ]
                .into_iter()
                .enumerate()
                {
                    let exp = if chip == "s3" {
                        vec![-4]
                    } else {
                        (0..count).map(|j| -4 - (j % 3) as i32).collect()
                    };
                    g.constants.insert(
                        w.into(),
                        Tensor {
                            dtype: 3,
                            dims,
                            exp: exp.clone(),
                            raw: bytemuck::cast_slice(&weights[i]),
                        },
                    );
                    g.constants.insert(
                        b.into(),
                        Tensor {
                            dtype: 6,
                            dims: vec![count],
                            exp,
                            raw: &bias[..4 * count],
                        },
                    );
                }
                g.constants.insert(
                    "t".into(),
                    Tensor {
                        dtype: 3,
                        dims: vec![256],
                        exp: vec![0],
                        raw: &table,
                    },
                );
                compile_graph(g, chip, mode, None).unwrap()
            };
            let fast = compile(PlanMode::Full);
            let small = compile(PlanMode::Small);
            let fast = Model::load(&fast).unwrap();
            let small = Model::load(&small).unwrap();
            assert_eq!(run(&fast, &input), run(&small, &input));
            let depth = |m: &Model<'_>| {
                m.operations()
                    .find_map(|o| match o.unwrap() {
                        Op::Conv { groups, .. } if groups > 1 => Some(groups as usize),
                        _ => None,
                    })
                    .unwrap()
            };
            assert_eq!(depth(&small), c);
            assert_eq!(depth(&fast), c.next_multiple_of(16));
        }
    }
}

#[test]
fn shuffle_writes_both_channel_intervals_without_losing_visible_transposes() {
    use nomi::qgraph::{Op, wide::WideOp};
    const H: usize = 3;
    const W: usize = 5;
    enum Cut {
        None,
        Split,
        Slices,
    }
    for (channels, nchw, cut, expose) in [
        (58, false, Cut::Split, false),
        (116, true, Cut::Split, false),
        (23, false, Cut::None, false),
        (18, true, Cut::Split, true),
        (24, true, Cut::Slices, false),
        (23, true, Cut::Slices, false),
        (48, false, Cut::Slices, false),
    ] {
        let split = !matches!(cut, Cut::None);
        let mut nodes = vec![node("Relu", &["x"], "b", &[])];
        let trans = |x: &str, y: &str, order: &[i64]| {
            node(
                "Transpose",
                &[x],
                y,
                &[("perm", Attr::Ints(order.to_vec()))],
            )
        };
        let cat = |x, y, z, axis| node("Concat", &[x, y], z, &[("axis", Attr::Int(axis))]);
        if nchw {
            nodes.push(trans("x", "l", &[0, 3, 1, 2]));
            nodes.push(trans("b", "r", &[0, 3, 1, 2]));
            nodes.push(cat("l", "r", "n", 1));
        } else {
            nodes.push(cat("x", "b", "c", 3));
            nodes.push(trans("c", "n", &[0, 3, 1, 2]));
        }
        nodes.extend([
            node("Reshape", &["n", "shape5"], "a", &[]),
            trans("a", "z", &[0, 2, 1, 3, 4]),
            node("Reshape", &["z", "shape4"], "m", &[]),
        ]);
        let mut outs = vec!["y"];
        if split {
            if matches!(cut, Cut::Slices) {
                // Reversed export order, negative index and an open upper bound.
                nodes.push(node("Slice", &["m", "half", "end", "axis"], "v", &[]));
                nodes.push(node("Slice", &["m", "begin", "half", "axis"], "u", &[]));
            } else {
                let mut n = node("Split", &["m", "sizes"], "u", &[("axis", Attr::Int(1))]);
                n.outs.push("v".into());
                nodes.push(n);
            }
            nodes.extend([
                node("RequantizeLinear", &["u", "scale", "zero"], "q", &[]),
                trans("q", "l0", &[0, 2, 3, 1]),
                trans("v", "r0", &[0, 2, 3, 1]),
                cat("l0", "r0", "y", 3),
            ]);
            outs.push("u");
        } else {
            nodes.push(trans("m", "y", &[0, 2, 3, 1]));
        }
        if expose {
            outs.push("a");
        }
        let bytes = |dims: &[usize]| {
            dims.iter()
                .flat_map(|&v| (v as i64).to_le_bytes())
                .collect::<Vec<_>>()
        };
        let a = bytes(&[1, 2, channels, H, W]);
        let b = bytes(&[1, 2 * channels, H, W]);
        let sizes = bytes(&[channels, channels]);
        let begin = 0i64.to_le_bytes();
        let half = (-(channels as i64)).to_le_bytes();
        let end = i64::MAX.to_le_bytes();
        let axis = (-3i64).to_le_bytes();
        let compile = |mode| {
            let mut g = graph(&[1, H, W, channels], nodes.clone(), &outs);
            if split {
                g.vals.insert("v".into(), g.vals["u"].clone());
                g.constants.insert(
                    "scale".into(),
                    Tensor {
                        dtype: 1,
                        dims: vec![],
                        raw: &[0, 0, 128, 63],
                        exp: vec![0],
                    },
                );
                g.constants.insert(
                    "zero".into(),
                    Tensor {
                        dtype: 3,
                        dims: vec![],
                        raw: &[0],
                        exp: vec![0],
                    },
                );
            }
            for (name, data) in [
                ("shape5", a.as_slice()),
                ("shape4", &b),
                ("sizes", &sizes),
                ("begin", &begin),
                ("half", &half),
                ("axis", &axis),
                ("end", &end),
            ] {
                g.constants.insert(
                    name.into(),
                    Tensor {
                        dtype: 7,
                        dims: vec![data.len() / 8],
                        raw: data,
                        exp: vec![0],
                    },
                );
            }
            compile_graph(g, "p4", mode, None).unwrap()
        };
        let fast = compile(PlanMode::Full);
        let ordinary = compile(PlanMode::Small);
        let fast = Model::load(&fast).unwrap();
        let count = fast
            .operations()
            .filter(|v| matches!(v, Ok(Op::Wide(WideOp::Interleave { .. }))))
            .count();
        assert_eq!(
            count,
            if expose {
                0
            } else if split && channels.is_multiple_of(2) {
                2
            } else {
                1
            }
        );
        let x: Vec<i8> = (0..H * W * channels).map(|i| (i * 79 + 53) as i8).collect();
        let got = run(&fast, &x);
        assert_eq!(got, run(&Model::load(&ordinary).unwrap(), &x));
        assert_eq!(
            got[0],
            x.iter().flat_map(|&v| [v, v.max(0)]).collect::<Vec<_>>()
        );
    }
}

#[test]
fn private_scalar_add_uses_saturated_codes_for_the_activation() {
    let input: Vec<_> = (i8::MIN..=i8::MAX).collect();
    let table: Vec<_> = input.iter().map(|&x| (x as u8).wrapping_mul(17)).collect();
    for bias in [-128i8, -23, 0, 7, 127] {
        let scalar = [bias as u8];
        let mut g = graph(
            &[1, 16, 16, 1],
            vec![
                node("Add", &["x", "b"], "sum", &[]),
                node("Sigmoid", &["sum"], "y", &[("lut", Attr::Text("t".into()))]),
            ],
            &["y"],
        );
        g.vals.get_mut("sum").unwrap().exp = 2;
        for (name, raw) in [("b", scalar.as_slice()), ("t", &table)] {
            g.constants.insert(
                name.into(),
                Tensor {
                    dtype: 3,
                    dims: vec![raw.len()],
                    exp: vec![0],
                    raw,
                },
            );
        }
        let mut exposed = g.clone();
        exposed.outputs.push("sum".into());
        for chip in ["p4", "s3"] {
            let pack = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
            let model = Model::load(&pack).unwrap();
            let reference = compile_graph(exposed.clone(), chip, PlanMode::Full, None).unwrap();
            let reference = Model::load(&reference).unwrap();
            assert_eq!(model.operations().count(), 1);
            assert_eq!(reference.operations().count(), 2);
            let actual = run(&model, &input);
            let expected = run(&reference, &input);
            assert_eq!(actual[0], expected[0]);
            for (i, &code) in input.iter().enumerate() {
                let sum = code.saturating_add(bias);
                assert_eq!(expected[1][i], sum);
                assert_eq!(actual[0][i] as u8, table[(i16::from(sum) + 128) as usize]);
            }
        }
        g.constants.get_mut("b").unwrap().exp = vec![1];
        assert!(compile_graph(g, "p4", PlanMode::Full, None).is_err());
    }
}
