use super::*;
use crate::compile::test_model::{node, pack, run, value};
use crate::onnx::Attr;

fn chain(channels: i64) -> Graph {
    let filter = |name: &str, dims: &[i64]| Tensor {
        name: name.into(),
        dtype: 1,
        dims: dims.to_vec(),
        floats: (0..dims.iter().product())
            .map(|i: i64| ((i * 7 % 13) - 6) as f32 / 5.)
            .collect(),
        ..Default::default()
    };
    let geometry = |name: &str, values: &[i64]| Attr {
        name: name.into(),
        ints: values.to_vec(),
        ..Default::default()
    };
    let mut pw = node("Conv", &["x", "pw", "b"], &["large"]);
    pw.attrs.push(geometry("kernel_shape", &[1; 2]));
    let mut dw = node("Conv", &["relu", "dw", "b"], &["y"]);
    dw.attrs = vec![
        geometry("kernel_shape", &[3; 2]),
        geometry("pads", &[1; 4]),
        geometry("strides", &[2; 2]),
        Attr {
            name: "group".into(),
            int: channels,
            ..Default::default()
        },
    ];
    Graph {
        inputs: vec![value("x", &[1, 3, 7, 5])],
        values: vec![
            value("large", &[1, channels, 7, 5]),
            value("relu", &[1, channels, 7, 5]),
        ],
        outputs: vec![value("y", &[1, channels, 4, 3])],
        initializers: vec![
            filter("pw", &[channels, 3, 1, 1]),
            filter("b", &[channels]),
            filter("dw", &[channels, 1, 3, 3]),
        ],
        nodes: vec![pw, node("Relu", &["large"], &["relu"]), dw],
    }
}

#[test]
fn tiled_filters_and_partial_tail_preserve_channel_order() {
    let graph = chain(67);
    let (before, expected) = run(&pack(&graph, Mode::Standard).unwrap());
    let compact = pack(&graph, Mode::Compact).unwrap();
    let (peak, got) = run(&compact);
    assert!(peak < before);
    assert_eq!(expected, got);
    let model = nomi::graph::Model::load(&compact).unwrap();
    assert!(model.operations().count() > graph.nodes.len());
    let tight = pack(&graph, Mode::Budget((peak as u64 - 1) * 4)).unwrap();
    let (smaller, got) = run(&tight);
    assert!(smaller < peak);
    assert_eq!(expected, got);
}

#[test]
fn exporting_a_producer_or_activation_keeps_every_channel() {
    for v in 0..2 {
        let mut graph = chain(33);
        graph.outputs.push(graph.values[v].clone());
        let reference = pack(&graph, Mode::Standard).unwrap();
        let compact = pack(&graph, Mode::Compact).unwrap();
        assert_eq!(run(&reference).1, run(&compact).1);
        assert_eq!(
            nomi::graph::Model::load(&compact)
                .unwrap()
                .operations()
                .count(),
            3
        );
    }
}
