//! Compute only the suffix observed by a temporal classifier.
//! Run after shape inference so NWC extents come from the graph, not exporter hints.
use super::{Graph, Node, axis, geometry};
use anyhow::{Result, ensure};
use std::collections::HashMap;

type Shapes = HashMap<String, Vec<usize>>;

fn tail_after_transpose(
    g: &Graph<'_>,
    shapes: &Shapes,
    n: &Node,
    slice: &Node,
) -> Result<Option<usize>> {
    if n.op != "Transpose"
        || n.ints("perm")? != [0, 2, 1]
        || slice.op != "Slice"
        || slice.ins[0] != n.outs[0]
        || slice.ins.len() != 5
    {
        return Ok(None);
    }
    let x = &n.ins[0];
    let mid = &n.outs[0];
    let y = &slice.outs[0];
    let src = &shapes[x];
    if src[0] != 1 || g.vals[mid].exp != g.vals[y].exp || g.vals[mid].dtype != g.vals[y].dtype {
        return Ok(None);
    }
    let axes = g.constants[&slice.ins[3]].ints()?;
    let ends = g.constants[&slice.ins[2]].ints()?;
    let frames = shapes[y][2];
    Ok((axes.len() == 1
        && axis(axes[0], 3)? == 2
        && frames < src[1]
        && super::shape::slice_bound(ends[0], src[1]) == src[1])
        .then_some(frames))
}

pub(super) fn trim(g: &mut Graph<'_>, shapes: &mut Shapes) -> Result<()> {
    if !g.nodes.iter().any(|n| n.op == "Slice") {
        return Ok(());
    }
    let mut uses = HashMap::new();
    for name in g.nodes.iter().flat_map(|n| &n.ins).chain(&g.outputs) {
        *uses.entry(name.as_str()).or_insert(0) += 1;
    }
    let mut targets = HashMap::new();
    for (i, pair) in g.nodes.windows(2).enumerate() {
        if uses.get(pair[0].outs[0].as_str()) == Some(&1)
            && let Some(frames) = tail_after_transpose(g, shapes, &pair[0], &pair[1])?
        {
            targets.insert(i, frames);
        }
    }
    if targets.is_empty() {
        return Ok(());
    }
    // At a branch the largest requested suffix covers all consumers.
    // Unknown operations and graph outputs demand the entire source.
    let mut need = HashMap::new();
    for name in &g.outputs {
        need.insert(name.clone(), usize::MAX);
    }
    let mut edges = HashMap::new();
    for (i, node) in g.nodes.iter().enumerate().rev() {
        if i > 0 && targets.contains_key(&(i - 1)) {
            continue;
        }
        let x = &node.ins[0];
        let y = &node.outs[0];
        let input = &shapes[x];
        let output = &shapes[y];
        let keep = need.get(y).copied().unwrap_or(usize::MAX);
        let mut reads = None;
        if let Some(&frames) = targets.get(&i) {
            reads = Some((1, frames));
        } else if node.outs.len() == 1
            && matches!(input.as_slice(), [1, _, _])
            && matches!(output.as_slice(), [1, _, _])
            && keep < output[1]
        {
            match node.op.as_str() {
                "Conv" | "DilatedConv" | "AveragePool"
                    if matches!(geometry(node)?, (_, [1, 1], [0, 0])) =>
                {
                    // A valid stride-one kernel uses each requested frame
                    // and the same left halo, including dilated taps.
                    reads = Some((1, input[1] - (output[1] - keep)));
                }
                "SpatialPad" if node.ints("pads")?[3] == 0 && keep <= input[1] => {
                    reads = Some((1, keep));
                }
                "Sigmoid" | "Swish" | "Relu" | "LUT" if input == output => reads = Some((1, keep)),
                "Add" | "Mul" if input == output && shapes.get(&node.ins[1]) == Some(input) => {
                    reads = Some((2, keep))
                }
                _ => (),
            }
            if reads.is_some() {
                shapes.get_mut(y).unwrap()[1] = keep;
            }
        }
        for (j, name) in node.ins.iter().enumerate() {
            let want = match reads {
                Some((count, rows)) if j < count => {
                    edges.insert((i, j), rows);
                    rows
                }
                _ => usize::MAX,
            };
            let max = need.entry(name.clone()).or_insert(0);
            *max = (*max).max(want);
        }
    }
    let nodes = std::mem::take(&mut g.nodes);
    let mut aliases = HashMap::<String, String>::new();
    for (i, mut node) in nodes.iter().cloned().enumerate() {
        if i > 0 && targets.contains_key(&(i - 1)) {
            continue;
        }
        if targets.contains_key(&i) {
            node.outs.clone_from(&nodes[i + 1].outs);
        }
        for (j, src) in node.ins.iter_mut().enumerate() {
            if let Some(alias) = aliases.get(src) {
                src.clone_from(alias);
            }
            let Some(&frames) = edges.get(&(i, j)) else {
                continue;
            };
            let [1, w, c] = shapes[src].as_slice() else {
                unreachable!()
            };
            ensure!(frames <= *w);
            if frames == *w {
                continue;
            }
            let name = format!("{}.tail.{i}.{j}", node.name);
            ensure!(!g.vals.contains_key(&name) && !g.constants.contains_key(&name));
            shapes.insert(name.clone(), vec![1, frames, *c]);
            g.vals.insert(name.clone(), g.vals[src].clone());
            g.nodes.push(Node {
                op: "FrameTail".into(),
                name: name.clone(),
                ins: vec![std::mem::replace(src, name.clone())],
                outs: vec![name],
                attrs: HashMap::new(),
            });
        }
        if node.op == "SpatialPad" && edges.contains_key(&(i, 0)) {
            aliases.insert(node.outs[0].clone(), node.ins[0].clone());
        } else {
            g.nodes.push(node);
        }
    }
    Ok(())
}
