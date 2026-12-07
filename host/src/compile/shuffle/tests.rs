use super::*;
use crate::onnx::{Attr, Model, Value};

fn value(name: &str, dims: &[i64]) -> Value {
    Value {
        name: name.into(),
        ty: Some(onnx::Type {
            tensor: Some(onnx::TensorType {
                elem: 1,
                shape: Some(onnx::Shape {
                    dims: dims.iter().map(|&n| onnx::Dim { size: Some(n) }).collect(),
                }),
            }),
        }),
    }
}

fn node(kind: &str, inputs: &[&str], outputs: &[&str]) -> Node {
    Node {
        kind: kind.into(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

fn graph(channels: i64, layers: usize) -> Graph {
    let full = [1, 2 * channels, 3];
    let half = [1, channels, 3];
    let groups = [1, 2, channels, 3];
    let swap = [1, channels, 2, 3];
    let constant = |name: &str, dims: &[i64]| Tensor {
        name: name.into(),
        dtype: 7,
        dims: vec![dims.len() as i64],
        ints: dims.to_vec(),
        ..Default::default()
    };
    let axis = Attr {
        name: "axis".into(),
        int: 1,
        ..Default::default()
    };
    let mut split = node("Split", &["x", "sizes"], &["left", "right"]);
    split.attrs.push(axis.clone());
    let mut g = Graph {
        nodes: vec![split],
        initializers: vec![
            constant("sizes", &[channels; 2]),
            constant("groups", &groups),
            constant("full", &full),
        ],
        inputs: vec![value("x", &full)],
        outputs: vec![value("y", &full)],
        values: vec![
            value("left", &half),
            value("right", &half),
            value("join", &full),
            value("g", &groups),
            value("swap", &swap),
        ],
    };
    let mut edge = "right".to_string();
    for i in 0..layers {
        let next = format!("relu{i}");
        g.nodes.push(node("Relu", &[&edge], &[&next]));
        g.values.push(value(&next, &half));
        edge = next;
    }
    let mut join = node("Concat", &["left", &edge], &["join"]);
    join.attrs.push(axis);
    let mut transpose = node("Transpose", &["g"], &["swap"]);
    transpose.attrs.push(Attr {
        name: "perm".into(),
        ints: vec![0, 2, 1, 3],
        ..Default::default()
    });
    g.nodes.extend([
        join,
        node("Reshape", &["join", "groups"], &["g"]),
        transpose,
        node("Reshape", &["swap", "full"], &["y"]),
    ]);
    g
}

fn pack(g: &Graph, mode: Mode) -> Result<Vec<u8>> {
    compile(
        Model {
            graph: Some(g.clone()),
            opset: vec![onnx::Opset {
                version: 13,
                ..Default::default()
            }],
        },
        mode,
        None,
    )
}

fn run(bytes: &[u8]) -> (usize, Vec<Vec<u32>>) {
    let model = nomi::graph::Model::load(bytes).unwrap();
    let mut arena = vec![1234.; model.arena_elements()];
    for (i, v) in model.input_mut(&mut arena).unwrap().iter_mut().enumerate() {
        *v = (i as i32 * if i % 3 == 0 { -1 } else { 1 }) as f32;
    }
    model.run(&mut arena).unwrap();
    let outputs = (0..model.output_count())
        .map(|i| {
            model
                .output(i)
                .unwrap()
                .read(&arena)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect();
    (arena.len(), outputs)
}

#[test]
fn odd_even_channels_and_branch_lengths_fit_the_exact_budget() {
    for channels in [1, 2, 3, 7, 8, 17, 232] {
        for depth in [1, 2, 3] {
            let g = graph(channels, depth);
            let (before, expected) = run(&pack(&g, Mode::Standard).unwrap());
            let (peak, actual) = run(&pack(&g, Mode::Compact).unwrap());
            assert_eq!(peak, 9 * channels as usize);
            assert!(peak < before);
            assert_eq!(actual, expected);
            assert_eq!(
                run(&pack(&g, Mode::Budget(peak as u64 * 4)).unwrap()).1,
                expected
            );
            assert!(pack(&g, Mode::Budget(peak as u64 * 4 - 1)).is_err());
        }
    }
}

#[test]
fn exported_source_and_private_edges_keep_their_original_values() {
    for name in ["x", "left", "right", "relu0", "join", "g", "swap"] {
        let mut g = graph(3, 2);
        g.outputs.push(
            g.inputs
                .iter()
                .chain(&g.values)
                .find(|v| v.name == name)
                .unwrap()
                .clone(),
        );
        assert_eq!(
            run(&pack(&g, Mode::Compact).unwrap()).1,
            run(&pack(&g, Mode::Standard).unwrap()).1
        );
    }
}

#[test]
fn shared_reshape_owner_survives_a_later_shuffle() {
    let mut g = graph(3, 1);
    g.values.push(value("view", &[1, 6, 3]));
    g.nodes[0].input[0] = "view".into();
    g.nodes
        .insert(0, node("Reshape", &["x", "full"], &["view"]));
    g.outputs.push(g.inputs[0].clone());
    assert_eq!(
        run(&pack(&g, Mode::Compact).unwrap()).1,
        run(&pack(&g, Mode::Standard).unwrap()).1
    );
}

#[test]
fn pytorch_half_slices_compile_to_the_same_plan_as_split() {
    let mut g = graph(7, 2);
    let expected = pack(&g, Mode::Compact).unwrap();
    let mut prefix: Vec<_> = [("zero", 0), ("mid", 7), ("end", i64::MAX), ("axis", -2)]
        .into_iter()
        .map(|(name, v)| {
            let mut n = node("Constant", &[], &[name]);
            n.attrs.push(Attr {
                name: "value".into(),
                tensor: Some(Box::new(Tensor {
                    dtype: 7,
                    dims: vec![1],
                    ints: vec![v],
                    ..Default::default()
                })),
                ..Default::default()
            });
            n
        })
        .collect();
    prefix.push(node("Slice", &["x", "zero", "mid", "axis"], &["left"]));
    prefix.push(node("Slice", &["x", "mid", "end", "axis"], &["right"]));
    g.nodes.splice(0..1, prefix);
    assert_eq!(pack(&g, Mode::Compact).unwrap(), expected);
    g.nodes[5].input[1] = "zero".into();
    assert!(pack(&g, Mode::Compact).is_err()); // overlapping crop contradicts its declared shape
}
