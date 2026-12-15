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
