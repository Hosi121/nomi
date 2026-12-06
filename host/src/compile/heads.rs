//! Keep shared producers in topological order and try finishing private output
//! branches in increasing output size. Values with no consumers run last.
use crate::onnx::{Graph, Node};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq)]
enum Readers {
    Unused,
    Head(usize),
    Shared,
}

impl Readers {
    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unused, r) | (r, Self::Unused) => r,
            (a, b) if a == b => a,
            _ => Self::Shared,
        }
    }
}

pub(super) fn smallest_first(
    g: &Graph,
    nodes: &[(Node, bool)],
    shapes: &HashMap<String, Vec<u32>>,
) -> Option<Vec<(Node, bool)>> {
    if g.outputs.len() < 2 {
        return None;
    }
    let mut outputs: Vec<_> = g.outputs.iter().collect();
    outputs.sort_by_key(|v| shapes[&v.name].iter().product::<u32>());
    let mut users: HashMap<_, _> = outputs
        .iter()
        .enumerate()
        .map(|(i, v)| (v.name.as_str(), Readers::Head(i)))
        .collect();
    let mut ranks = vec![0; nodes.len()];
    for (i, (node, _)) in nodes.iter().enumerate().rev() {
        let readers = node
            .output
            .iter()
            .filter_map(|v| users.get(v.as_str()).copied())
            .fold(Readers::Unused, Readers::union);
        ranks[i] = match readers {
            Readers::Shared => 0,
            Readers::Head(n) => n + 1,
            Readers::Unused => usize::MAX,
        };
        for input in &node.input {
            let entry = users.entry(input.as_str()).or_insert(Readers::Unused);
            *entry = entry.union(readers);
        }
    }
    if ranks.is_sorted() {
        return None;
    }
    let mut order: Vec<_> = (0..nodes.len()).collect();
    order.sort_by_key(|&i| ranks[i]);
    Some(order.into_iter().map(|i| nodes[i].clone()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::Value;

    #[test]
    fn private_heads_follow_shared_producers_and_preserve_export_order() {
        let graph = Graph {
            outputs: ["large", "small"]
                .map(|name| Value {
                    name: name.into(),
                    ..Value::default()
                })
                .into(),
            ..Graph::default()
        };
        let node = |input: &str, output: &str| {
            (
                Node {
                    input: vec![input.into()],
                    output: vec![output.into()],
                    ..Node::default()
                },
                false,
            )
        };
        let nodes = [
            node("x", "shared"),
            node("shared", "large"),
            node("large", "unused"),
            node("shared", "small"),
        ];
        let shapes = HashMap::from([("large".into(), vec![8]), ("small".into(), vec![2])]);
        let ordered = smallest_first(&graph, &nodes, &shapes).unwrap();
        let actual: Vec<_> = ordered.iter().map(|(n, _)| n.output[0].as_str()).collect();
        assert_eq!(actual, ["shared", "small", "large", "unused"]);
        assert_eq!(graph.outputs[0].name, "large");
    }
}
