use super::*;
use crate::onnx::{Model, Value};

pub(super) fn value(name: &str, dims: &[i64]) -> Value {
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

pub(super) fn node(kind: &str, inputs: &[&str], outputs: &[&str]) -> Node {
    Node {
        kind: kind.into(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

pub(super) fn pack(g: &Graph, mode: Mode) -> Result<Vec<u8>> {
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

pub(super) fn run(bytes: &[u8]) -> (usize, Vec<Vec<u32>>) {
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
fn squeeze_checks_singleton_axes_before_sharing_storage() {
    let mut g = Graph {
        inputs: vec![value("x", &[1, 3, 1, 5])],
        outputs: vec![value("y", &[1, 3, 5])],
        nodes: vec![node("Squeeze", &["x", "axes"], &["y"])],
        initializers: vec![Tensor {
            name: "axes".into(),
            dtype: 7,
            dims: vec![1],
            ints: vec![-2],
            ..Default::default()
        }],
        ..Default::default()
    };
    let bytes = pack(&g, Mode::Compact).unwrap();
    assert_eq!(run(&bytes).0, 15);
    assert_eq!(
        nomi::graph::Model::load(&bytes)
            .unwrap()
            .operations()
            .count(),
        0
    );
    g.initializers[0].ints[0] = 1;
    assert!(pack(&g, Mode::Compact).is_err());
    g.initializers[0].ints = vec![2, -2];
    g.initializers[0].dims = vec![2];
    assert!(pack(&g, Mode::Compact).is_err());
    g.nodes[0].input.truncate(1);
    g.outputs[0] = value("y", &[3, 5]);
    assert_eq!(run(&pack(&g, Mode::Compact).unwrap()).0, 15);
}
