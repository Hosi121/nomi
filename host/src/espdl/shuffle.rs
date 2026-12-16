//! Fuse a two-group channel shuffle. Match the permutations and every
//! intermediate shape, including when the exporter moved a transpose past
//! concatenation. Never drop a public output or a second consumer.
use super::{Compiler, Graph, Node, Op, reader::Attr};
use anyhow::{Result, ensure};
use nomi::qgraph::wide::WideOp;
use std::collections::{HashMap, HashSet};
type Shapes = HashMap<String, Vec<usize>>;
const NCHW: [i64; 4] = [0, 3, 1, 2];
const NHWC: [i64; 4] = [0, 2, 3, 1];

fn perm(n: &Node, order: &[i64]) -> bool {
    n.op == "Transpose" && n.ints("perm").ok() == Some(order)
}

struct Pattern<'a> {
    count: usize,
    nchw: bool,
    // Each output starts at this pair of channels in the two inputs.
    parts: Vec<(&'a str, usize)>,
}

// Shape inference has already checked unit strides and clamped both ends.
// A channel slice can be emitted directly only when it keeps whole pairs.
fn sliced_part<'a>(
    g: &Graph<'_>,
    shapes: &Shapes,
    n: &'a Node,
    src: &str,
) -> Option<(&'a str, usize)> {
    if n.op != "Slice" || n.ins.first()? != src || n.outs.len() != 1 {
        return None;
    }
    let starts = g.constants.get(n.ins.get(1)?)?.ints().ok()?;
    let axes = super::shape::slice_axes(g, n, starts.len()).ok()?;
    if starts.len() != 1 || axes.len() != 1 || super::axis(axes[0], 4).ok()? != 1 {
        return None;
    }
    let y = &n.outs[0];
    let offset = super::shape::slice_bound(starts[0], shapes[src][1]);
    (offset.is_multiple_of(2) && shapes[y][1].is_multiple_of(2)).then_some((y, offset / 2))
}

fn pattern<'a>(
    g: &Graph<'_>,
    shapes: &Shapes,
    uses: &HashMap<String, usize>,
    nodes: &'a [Node],
) -> Option<Pattern<'a>> {
    let cat = &nodes[0];
    if cat.op != "Concat" || cat.ins.len() != 2 {
        return None;
    }
    let x = &cat.ins[0];
    let [1, a, b, c] = *shapes.get(x)?.as_slice() else {
        return None;
    };
    if shapes.get(&cat.ins[1])? != &shapes[x] {
        return None;
    }
    let (nchw, k, h, w, channels) = match cat.int("axis").ok()? {
        1 => (true, 1, b, c, a),
        3 if perm(nodes.get(1)?, &NCHW) => (false, 2, a, b, c),
        _ => return None,
    };
    let (a, b, c) = (nodes.get(k)?, nodes.get(k + 1)?, nodes.get(k + 2)?);
    if a.op != "Reshape"
        || !perm(b, &[0, 2, 1, 3, 4])
        || c.op != "Reshape"
        || shapes[&a.outs[0]] != [1, 2, channels, h, w]
        || shapes[&c.outs[0]] != [1, channels * 2, h, w]
    {
        return None;
    }
    let mut count = k + 3;
    let steps = &nodes[..count];
    if !steps.windows(2).all(|pair| {
        let p = &pair[0].outs;
        p.len() == 1 && p[0] == pair[1].ins[0] && uses.get(&p[0]) == Some(&1)
    }) {
        return None;
    }
    let exp = g.vals.get(x)?.exp;
    if !cat
        .ins
        .iter()
        .chain(steps.iter().flat_map(|n| &n.outs))
        .all(|v| g.vals.get(v).is_some_and(|t| t.dtype == 3 && t.exp == exp))
    {
        return None;
    }
    let src = &c.outs[0];
    let byte = |v: &str| g.vals.get(v).is_some_and(|t| t.dtype == 3 && t.exp == exp);
    let parts = if let Some(n) = nodes.get(count)
        && uses.get(src) == Some(&1)
        && n.op == "Split"
        && n.ins[0] == *src
        && n.int("axis").ok() == Some(1)
        && n.outs.len() == 2
        && channels.is_multiple_of(2)
        && n.outs
            .iter()
            .all(|v| shapes[v] == [1, channels, h, w] && byte(v))
    {
        count += 1;
        vec![(n.outs[0].as_str(), 0), (n.outs[1].as_str(), channels / 2)]
    } else if let [left, right, ..] = &nodes[count..]
        && uses.get(src) == Some(&2)
        && let Some(a) = sliced_part(g, shapes, left, src)
        && let Some(b) = sliced_part(g, shapes, right, src)
        && byte(a.0)
        && byte(b.0)
    {
        count += 2;
        vec![a, b]
    } else {
        vec![(src.as_str(), 0)]
    };
    Some(Pattern { count, nchw, parts })
}

fn transpose(src: &str, dst: &str, perm: [i64; 4]) -> Node {
    Node {
        name: format!("{src}->{dst}"),
        op: "Transpose".into(),
        ins: vec![src.into()],
        outs: vec![dst.into()],
        attrs: HashMap::from([("perm".into(), Attr::Ints(perm.to_vec()))]),
    }
}

fn temporary(g: &mut Graph<'_>, shapes: &mut Shapes, v: &str) -> Result<String> {
    let name = format!("{v}.nhwc.{}", g.nodes.len());
    ensure!(
        !g.vals.contains_key(&name) && !g.constants.contains_key(&name),
        "duplicate NHWC name"
    );
    let s = &shapes[v];
    shapes.insert(name.clone(), vec![s[0], s[2], s[3], s[1]]);
    g.vals.insert(name.clone(), g.vals[v].clone());
    Ok(name)
}

pub(super) fn fold(g: &mut Graph<'_>, shapes: &mut Shapes) -> Result<()> {
    let nodes = std::mem::take(&mut g.nodes);
    let mut uses = HashMap::new();
    for v in g.outputs.iter().chain(nodes.iter().flat_map(|n| &n.ins)) {
        *uses.entry(v.clone()).or_insert(0) += 1;
    }
    let mut i = 0;
    let mut changed = false;
    while i < nodes.len() {
        let Some(p) = pattern(g, shapes, &uses, &nodes[i..]) else {
            g.nodes.push(nodes[i].clone());
            i += 1;
            continue;
        };
        changed = true;
        let mut ins = nodes[i].ins.clone();
        if p.nchw {
            for x in &mut ins {
                let label = temporary(g, shapes, x)?;
                g.nodes.push(transpose(x, &label, NHWC));
                *x = label;
            }
        }
        i += p.count;
        for (y, start) in p.parts {
            let tmp = temporary(g, shapes, y)?;
            g.nodes.push(Node {
                name: tmp.clone(),
                op: "Interleave".into(),
                ins: ins.clone(),
                outs: vec![tmp.clone()],
                attrs: HashMap::from([("start".into(), Attr::Int(start.try_into()?))]),
            });
            g.nodes.push(transpose(&tmp, y, NCHW));
        }
    }
    if changed {
        cancel(g, shapes)?;
    }
    Ok(())
}

// Only cancel equal-scale inverse pairs. An unrelated fanout or public
// NCHW output can keep the first transpose alive.
fn cancel(g: &mut Graph<'_>, shapes: &mut Shapes) -> Result<()> {
    let mut last: HashMap<String, String> = HashMap::new();
    let mut rename: HashMap<String, String> = HashMap::new();
    let mut paired = HashSet::new();
    for mut n in std::mem::take(&mut g.nodes) {
        for x in &mut n.ins {
            if let Some(replacement) = rename.get(x) {
                *x = replacement.clone();
            }
        }
        // A lookup is independent for each byte. Move it before the layout
        // change so that a later inverse permutation can still cancel it.
        if super::channels::byte_lookup(g, &n)
            && n.outs.len() == 1
            && let Some(src) = last.get(&n.ins[0])
            && g.vals[&n.outs[0]].dtype == 3
        {
            paired.insert(n.ins[0].clone());
            let y = n.outs[0].clone();
            let tmp = temporary(g, shapes, &y)?;
            n.ins[0] = src.clone();
            n.outs[0] = tmp.clone();
            g.nodes.push(n);
            n = transpose(&tmp, &y, NCHW);
        }
        let (x, y) = (&n.ins[0], &n.outs[0]);
        if n.op == "Transpose"
            && g.vals[x].dtype == 3
            && g.vals[y].dtype == 3
            && g.vals[x].exp == g.vals[y].exp
        {
            if perm(&n, &NCHW) {
                last.insert(y.clone(), x.clone());
            } else if perm(&n, &NHWC)
                && !g.outputs.contains(y)
                && let Some(src) = last.get(x)
            {
                paired.insert(x.clone());
                rename.insert(y.clone(), src.clone());
                continue;
            }
        }
        g.nodes.push(n);
    }
    for v in g.outputs.iter().chain(g.nodes.iter().flat_map(|n| &n.ins)) {
        paired.remove(v);
    }
    g.nodes.retain(|n| !paired.contains(&n.outs[0]));
    Ok(())
}

impl Compiler<'_> {
    pub(super) fn interleave(&self, n: &Node) -> Result<Op> {
        let (a, b, y) = (&n.ins[0], &n.ins[1], &n.outs[0]);
        let src = &self.shapes[a];
        let dst = &self.shapes[y];
        let start: usize = n.int("start")?.try_into()?;
        let pairs = dst[3] / 2;
        ensure!(
            src == &self.shapes[b]
                && src[..3] == dst[..3]
                && dst[3].is_multiple_of(2)
                && start + pairs <= src[3],
            "invalid channel interleave"
        );
        Ok(Op::Wide(WideOp::Interleave {
            left: self.spans[a],
            right: self.spans[b],
            dst: self.spans[y],
            stride: src[3].try_into()?,
            start: start.try_into()?,
            pairs: pairs.try_into()?,
        }))
    }
}
