use super::reader::{Attr, Graph, Node, Value};
use nomi::qgraph::Model;
use std::collections::HashMap;

pub(super) fn node(op: &str, inputs: &[&str], output: &str, attrs: &[(&str, Attr)]) -> Node {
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

pub(super) fn graph<'a>(dims: &[usize], nodes: Vec<Node>, outputs: &[&str]) -> Graph<'a> {
    let mut vals = HashMap::from([(
        "x".into(),
        Value {
            dims: dims.to_vec(),
            dtype: 3,
            exp: 0,
        },
    )]);
    for n in &nodes {
        // Intermediate dimensions must be inferred, even with stale exporter hints.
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

pub(super) fn run(model: &Model<'_>, input: &[i8]) -> Vec<Vec<i8>> {
    let mut arena = vec![87; model.arena_bytes()];
    model.input_mut(&mut arena).unwrap().copy_from_slice(input);
    model.run(&mut arena).unwrap();
    (0..model.output_count())
        .map(|j| model.output(j).unwrap().0.read(&arena).unwrap().to_vec())
        .collect()
}
