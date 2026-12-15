//! Keep awkward INT8 channel counts in full PIE vectors across a region.
//! The public shape and every scalar weight stay unchanged. A pointwise
//! filter ignores extra inputs, and a depthwise filter never mixes lanes.
use super::{Compiler, Graph, Node, Op, elems, geometry};
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};

type Shapes = HashMap<String, Vec<usize>>;

pub(super) fn byte_lookup(g: &Graph<'_>, n: &Node) -> bool {
    match n.op.as_str() {
        "Relu" | "LeakyRelu" | "LUT" => n.ins.len() == 1,
        "RequantizeLinear" => n.ins[1..].iter().all(|v| {
            g.constants
                .get(v)
                .is_some_and(|t| t.dims.iter().all(|&d| d == 1))
        }),
        _ => false,
    }
}

fn can_widen(c: usize) -> bool {
    c >= 24 && !c.is_multiple_of(16) && c.next_multiple_of(16) <= c + c / 3
}

fn compatible(g: &Graph<'_>, shapes: &Shapes, n: &Node) -> bool {
    let ([y], Some(x)) = (n.outs.as_slice(), n.ins.first()) else {
        return false;
    };
    if ![x, y].into_iter().all(|v| {
        g.vals.get(v).is_some_and(|t| t.dtype == 3)
            && shapes.get(v).is_some_and(|s| s.len() == 4 && s[0] == 1)
    }) {
        return false;
    }
    match n.op.as_str() {
        "Interleave" => can_widen(shapes[x][3]) || !can_widen(shapes[y][3]),
        "Conv" => {
            let ic = shapes[x][3];
            let oc = shapes[y][3];
            let Ok((k, _, _)) = geometry(n) else {
                return false;
            };
            match n.int("group") {
                Ok(1) => (k == [1, 1] && ic >= 16 && oc >= 16) || (k == [3, 3] && ic == 3),
                Ok(group) => k == [3, 3] && group as usize == ic && ic == oc,
                _ => false,
            }
        }
        "MaxPool" | "GlobalAveragePool" => n.ins.len() == 1,
        _ => byte_lookup(g, n),
    }
}

fn copy(src: &str, dst: &str) -> Node {
    Node {
        name: format!("{src}->{dst}"),
        op: "ChannelCopy".into(),
        ins: vec![src.into()],
        outs: vec![dst.into()],
        attrs: HashMap::new(),
    }
}

pub(super) fn align(g: &mut Graph<'_>, shapes: &mut Shapes) -> Result<()> {
    // Short eight-lane tails have dedicated kernels. On wider maps,
    // padding also unlocks the dense projections before and after them.
    let candidates: Vec<_> = g.nodes.iter().map(|n| compatible(g, shapes, n)).collect();
    // A partial classifier vector also makes the *whole* pixel stride
    // unaligned. Keep its padding through the independent channel sums so
    // that trimming copies one vector of scores, not a complete feature map.
    let pooled: HashSet<_> = g
        .nodes
        .iter()
        .zip(&candidates)
        .filter(|(n, ok)| **ok && n.op == "GlobalAveragePool")
        .map(|(n, _)| &n.ins[0])
        .collect();
    let mut selected = HashSet::new();
    for (n, &ok) in g.nodes.iter().zip(&candidates) {
        if !ok || n.op != "Conv" {
            continue;
        }
        if n.int("group")? > 1 {
            let x = &n.ins[0];
            let c = shapes[x][3];
            if can_widen(c) && (c >= 48 || !c.is_multiple_of(8)) {
                selected.insert(x.clone());
            }
        } else if pooled.contains(&n.outs[0]) && can_widen(shapes[&n.outs[0]][3]) {
            selected.insert(n.outs[0].clone());
        }
    }
    if selected.is_empty() {
        return Ok(());
    }
    let inputs = |n: &Node| if n.op == "Interleave" { 2 } else { 1 };
    loop {
        let count = selected.len();
        for (n, &ok) in g.nodes.iter().zip(&candidates) {
            if ok {
                let names = n.ins[..inputs(n)].iter().chain(&n.outs);
                if !names.clone().any(|v| selected.contains(v)) {
                    continue;
                }
                for v in names {
                    if can_widen(shapes[v][3]) {
                        selected.insert(v.clone());
                    }
                }
            }
        }
        if selected.len() == count {
            break;
        }
    }
    let mut wide = HashMap::new();
    for v in selected {
        let name = format!("{v}.lanes");
        ensure!(
            !g.vals.contains_key(&name) && !g.constants.contains_key(&name),
            "duplicate channel name"
        );
        let mut dims = shapes[&v].clone();
        dims[3] = dims[3].next_multiple_of(16);
        ensure!(elems(&dims)? <= u32::MAX as usize);
        g.vals.insert(name.clone(), g.vals[&v].clone());
        shapes.insert(name.clone(), dims);
        wide.insert(v, name);
    }
    let mut original: HashSet<_> = g.outputs.iter().cloned().collect();
    for (n, &ok) in g.nodes.iter().zip(&candidates) {
        if !ok {
            original.extend(n.ins.iter().cloned());
        }
    }
    let mut ready = HashSet::new();
    for (mut n, ok) in std::mem::take(&mut g.nodes).into_iter().zip(candidates) {
        if !ok
            || !n.ins[..inputs(&n)]
                .iter()
                .chain(&n.outs)
                .any(|v| wide.contains_key(v))
        {
            g.nodes.push(n);
            continue;
        }
        let x = &n.ins[0];
        let y = n.outs[0].clone();
        if n.op == "Conv" {
            // Check the original layout before substituting the physical sizes.
            let ic = shapes[x][3];
            let oc = shapes[&y][3];
            let w = &g.constants[n.ins.get(1).context("filter")?];
            ensure!(if n.int("group")? == 1 {
                w.dims[2..] == [ic, oc]
            } else {
                w.dims[2..] == [oc, 1]
            });
            n.op = "LaneConv".into();
        }
        let count = inputs(&n);
        for x in &mut n.ins[..count] {
            if let Some(w) = wide.get(x) {
                if ready.insert(x.clone()) {
                    g.nodes.push(copy(x, w));
                }
                *x = w.clone();
            }
        }
        if let Some(w) = wide.get(&y) {
            n.outs[0] = w.clone();
            ready.insert(y.clone());
        }
        g.nodes.push(n);
        if let Some(w) = wide.get(&y)
            && original.contains(&y)
        {
            g.nodes.push(copy(w, &y));
        }
    }
    Ok(())
}

impl Compiler<'_> {
    pub(super) fn copy_channels(&self, n: &Node, ops: &mut Vec<Op>) -> Result<()> {
        let (x, y) = (&n.ins[0], &n.outs[0]);
        let (s, d) = (&self.shapes[x], &self.shapes[y]);
        ensure!(s[..3] == d[..3] && self.exp(x)? == self.exp(y)?);
        if d[3] > s[3] {
            ops.push(Op::Fill {
                dst: self.spans[y],
                value: 0,
            });
        }
        self.add_copy(
            ops,
            (x, y),
            &[elems(&s[..3])?, s[3].min(d[3])],
            &[s[3], 1],
            &[d[3], 1],
            (0, 0),
        )
    }
}

pub(super) fn weights(
    source: &[u8],
    taps: usize,
    out: usize,
    targets: usize,
    filters: usize,
) -> Result<Vec<u8>> {
    ensure!(taps <= targets && out <= filters && source.len() == elems(&[taps, out])?);
    let mut padded = vec![0; elems(&[targets, filters])?];
    for first in (0..out).step_by(16) {
        let lanes = (out - first).min(16);
        let stride = (filters - first).min(16);
        let src = &source[first * taps..(first + lanes) * taps];
        for (row, dst) in src
            .chunks_exact(lanes)
            .zip(padded[first * targets..].chunks_exact_mut(stride))
        {
            dst[..lanes].copy_from_slice(row);
        }
    }
    Ok(padded)
}
