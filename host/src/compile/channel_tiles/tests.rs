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
    assert!(
        model
            .operations()
            .any(|op| matches!(op, Ok(Op::Relu { src, dst }) if src == dst))
    );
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

#[test]
fn video_depthwise_tiles_keep_per_channel_time_taps_and_partial_tail() {
    let channels = 35;
    let mut g = chain(channels);
    g.inputs[0] = value("x", &[1, 3, 4, 7, 5]);
    g.values[0] = value("large", &[1, channels, 4, 7, 5]);
    g.values[1] = value("relu", &[1, channels, 4, 7, 5]);
    g.outputs[0] = value("y", &[1, channels, 2, 4, 3]);
    g.initializers[0].dims.insert(2, 1);
    let dw = &mut g.initializers[2];
    dw.dims.insert(2, 3);
    dw.floats = (0..channels * 27)
        .map(|i| ((i * 17 % 31) as f32 - 15.0) / 8.0)
        .collect();
    g.nodes[0].attrs[0].ints = vec![1; 3];
    for attr in &mut g.nodes[2].attrs {
        match attr.name.as_str() {
            "kernel_shape" => attr.ints = vec![3; 3],
            "strides" => attr.ints = vec![2; 3],
            "pads" => attr.ints = vec![1; 6],
            _ => {}
        }
    }
    let (before, want) = run(&pack(&g, Mode::Standard).unwrap());
    let bytes = pack(&g, Mode::Compact).unwrap();
    let (after, got) = run(&bytes);
    assert!(after < before);
    assert_eq!(got, want);
    let model = nomi::graph::Model::load(&bytes).unwrap();
    let tiles = model
        .operations()
        .filter(|op| matches!(op, Ok(Op::VideoDepthwise { .. })))
        .count();
    assert!(tiles > 1);
}
