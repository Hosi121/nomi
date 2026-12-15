use super::reader::{Attr, Graph, Node, Tensor, Value};
use super::{PlanMode, compile_graph, shape};
use nomi::qgraph::Model;
use std::collections::HashMap;

fn node(op: &str, inputs: &[&str], output: &str, attrs: &[(&str, Attr)]) -> Node {
    let mut attrs: HashMap<_, _> = attrs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    attrs.insert("quant_type".into(), Attr::Text("S8".into()));
    Node {
        op: op.into(),
        name: output.into(),
        ins: inputs.iter().map(|n| n.to_string()).collect(),
        outs: vec![output.into()],
        attrs,
    }
}

fn graph<'a>(dims: &[usize], nodes: Vec<Node>, outputs: &[&str]) -> Graph<'a> {
    let mut vals = HashMap::from([(
        "x".into(),
        Value {
            dims: dims.to_vec(),
            dtype: 3,
            exp: 0,
        },
    )]);
    for n in &nodes {
        // Streaming exports can retain the training sequence length.
        vals.insert(
            n.outs[0].clone(),
            Value {
                dims: vec![1, 24, 16],
                dtype: 3,
                exp: 0,
            },
        );
    }
    Graph {
        nodes,
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        constants: HashMap::new(),
        input: "x".into(),
        vals,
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

fn run(model: &Model<'_>, input: &[i8]) -> Vec<Vec<i8>> {
    let mut arena = vec![87; model.arena_bytes()];
    model.input_mut(&mut arena).unwrap().copy_from_slice(input);
    model.run(&mut arena).unwrap();
    (0..model.output_count())
        .map(|j| model.output(j).unwrap().0.read(&arena).unwrap().to_vec())
        .collect()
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
