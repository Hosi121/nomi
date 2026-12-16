//! Express exporter variants in terms of the graph operations used by the planner.
use super::reader::{Attr, Graph, Node};
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};

/// Compose a matrix transpose with the exporter's 16-column packing.
/// The two reshapes do not change byte order. Each group of 16 rows of
/// the original input can be transposed straight into a complete panel.
pub(super) fn pack_transposes(
    g: &mut Graph<'_>,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<()> {
    let perm = |n: &Node| {
        let axes = n.ints("perm")?;
        axes.iter()
            .map(|&i| super::axis(i, axes.len()))
            .collect::<Result<Vec<_>>>()
    };
    let mut uses = HashMap::new();
    for input in g.nodes.iter().flat_map(|n| &n.ins).chain(&g.outputs) {
        *uses.entry(input.as_str()).or_insert(0) += 1;
    }
    let mut folds = vec![];
    for (i, chain) in g.nodes.windows(4).enumerate() {
        let [first, split, pack, last] = chain else {
            unreachable!()
        };
        if first.op != "Transpose"
            || split.op != "Reshape"
            || pack.op != "Transpose"
            || last.op != "Reshape"
            || perm(first)? != [0, 1, 3, 2]
            || perm(pack)? != [0, 1, 3, 2, 4]
            || !chain.windows(2).all(|p| {
                p[0].outs.len() == 1
                    && p[0].outs[0] == p[1].ins[0]
                    && uses[p[0].outs[0].as_str()] == 1
            })
        {
            continue;
        }
        let x = &first.ins[0];
        let &[1, heads, rows, cols] = shapes[x].as_slice() else {
            continue;
        };
        if rows.is_multiple_of(16)
            && cols.is_multiple_of(4)
            && shapes[&split.outs[0]] == [1, heads, cols, rows / 16, 16]
            && shapes[&last.outs[0]] == [1, heads, cols, rows]
            && g.vals[x].dtype == 3
            && chain.iter().all(|n| {
                let output = &g.vals[&n.outs[0]];
                output.dtype == 3 && output.exp == g.vals[x].exp
            })
        {
            folds.push(i);
        }
    }
    for i in folds.into_iter().rev() {
        let src = g.nodes[i].ins[0].clone();
        let n = &mut g.nodes[i + 3];
        n.op = "PackTranspose".into();
        n.ins = vec![src];
        g.nodes.drain(i..i + 3);
    }
    Ok(())
}

/// Several branches may widen one INT8 tensor before reducing it. Share
/// identical INT16 conversions and delay the other exponents until needed.
/// Only cross reductions of this same group, never a producer dependency.
pub(super) fn schedule_widening(g: &mut Graph<'_>) {
    let mut aliases = HashMap::<String, String>::new();
    let mut pending = Vec::<Node>::new();
    let mut converted = HashMap::<_, String>::new();
    let mut source = None;
    for mut node in std::mem::take(&mut g.nodes) {
        for name in &mut node.ins {
            if let Some(original) = aliases.get(name) {
                name.clone_from(original);
            }
        }
        if node.op == "RequantizeLinear"
            && let ([x, params @ ..], [y]) = (node.ins.as_slice(), node.outs.as_slice())
            && g.vals.get(x).is_some_and(|v| v.dtype == 3)
            && let Some(out) = g.vals.get(y).filter(|v| v.dtype == 5)
            && !g.outputs.contains(y)
            // Exporters give equivalent scales and zero points distinct
            // names. Compare their contents and never move dynamic inputs.
            && let Some(constants) = params.iter().map(|p| {
                g.constants.get(p).map(|t| (t.dtype, &t.dims, &t.exp, t.raw))
            }).collect::<Option<Vec<_>>>()
        {
            if source.as_ref() != Some(x) {
                g.nodes.append(&mut pending);
                converted.clear();
                source = Some(x.clone());
            }
            let key = (out.exp, constants);
            if let Some(original) = converted.get(&key) {
                aliases.insert(y.clone(), original.clone());
            } else {
                converted.insert(key, y.clone());
                pending.push(node);
            }
            continue;
        }
        if node.op == "ReduceMean"
            && converted.values().any(|y| y == &node.ins[0])
            && node.ins[1..].iter().all(|n| g.constants.contains_key(n))
        {
            if let Some(i) = pending.iter().position(|cast| cast.outs[0] == node.ins[0]) {
                g.nodes.push(pending.remove(i));
            }
        } else {
            g.nodes.append(&mut pending);
            converted.clear();
            source = None;
        }
        g.nodes.push(node);
    }
    g.nodes.append(&mut pending);
}

pub(super) fn normalize(g: &mut Graph<'_>) -> Result<()> {
    let mut nodes = Vec::with_capacity(g.nodes.len());
    let read: HashSet<String> = g
        .nodes
        .iter()
        .flat_map(|n| n.ins.iter())
        .chain(&g.outputs)
        .cloned()
        .collect();
    for mut n in std::mem::take(&mut g.nodes) {
        if n.op == "ProposalTopKSelect" {
            ensure!(n.ins.len() == 3 && n.outs.len() == 3);
            let k = n.int("topk")?;
            let ranks = format!("{}.proposal_indices", n.name);
            ensure!(!g.vals.contains_key(&ranks) && !g.constants.contains_key(&ranks));
            g.vals.insert(
                ranks.clone(),
                super::reader::Value {
                    dims: vec![k.try_into()?],
                    dtype: 6,
                    exp: 0,
                },
            );
            nodes.push(Node {
                name: ranks.clone(),
                op: "ProposalIndices".into(),
                ins: vec![n.ins[0].clone()],
                outs: vec![ranks.clone()],
                attrs: n.attrs.clone(),
            });
            for (i, source) in [1, 0, 2].into_iter().enumerate() {
                if read.contains(&n.outs[i]) {
                    nodes.push(Node {
                        name: format!("{}.gather_{i}", n.name),
                        op: "ProposalGather".into(),
                        ins: vec![ranks.clone(), n.ins[source].clone()],
                        outs: vec![n.outs[i].clone()],
                        attrs: HashMap::from([
                            ("quant_type".into(), Attr::Text("S16".into())),
                            ("anchor".into(), Attr::Int(i64::from(i == 2))),
                        ]),
                    });
                }
            }
            continue;
        }
        if n.op == "TopK" && n.outs.len() == 2 && !read.contains(&n.outs[1]) {
            n.outs.truncate(1);
            n.op = "TopKValues".into();
        }
        if matches!(n.op.as_str(), "Add" | "Mul")
            && n.ins.len() == 2
            && g.constants.contains_key(&n.ins[0])
            && !g.constants.contains_key(&n.ins[1])
        {
            n.ins.swap(0, 1);
        }
        if n.op == "Resize" && n.text("mode")? == "nearest" {
            let x = n.ins.first().context("missing resize source")?;
            let y = n.outs.first().context("missing resize result")?;
            let source = g.vals.get(x).context("resize source metadata")?;
            let result = g.vals.get(y).context("resize result metadata")?;
            if source.dtype == 3 && result.dtype == 3 && source.exp != result.exp {
                let scaled = format!("{}.scaled_input", n.name);
                ensure!(!g.vals.contains_key(&scaled) && !g.constants.contains_key(&scaled));
                let mut value = source.clone();
                value.exp = result.exp;
                g.vals.insert(scaled.clone(), value);
                nodes.push(Node {
                    name: scaled.clone(),
                    op: "RequantizeLinear".into(),
                    ins: vec![x.clone()],
                    outs: vec![scaled.clone()],
                    attrs: HashMap::from([("quant_type".into(), Attr::Text("S8".into()))]),
                });
                n.ins[0] = scaled;
            }
        }
        let temporal = matches!(n.op.as_str(), "Conv" | "AveragePool")
            && n.attrs
                .get("kernel_shape")
                .is_some_and(|a| matches!(a,Attr::Ints(k) if k.len()==1));
        if temporal {
            if n.op == "Conv" {
                // A temporal NWC convolution is an NHWC convolution of height one.
                let w = g
                    .constants
                    .get(n.ins.get(1).context("missing filter")?)
                    .context("constant temporal filter")?;
                ensure!(w.dims.len() == 3);
                let mut w = w.clone();
                w.dims.insert(0, 1);
                let filter = format!("{}.temporal_filter", n.name);
                ensure!(!g.constants.contains_key(&filter) && !g.vals.contains_key(&filter));
                g.constants.insert(filter.clone(), w);
                n.ins[1] = filter;
            } else {
                ensure!(
                    matches!(n.attrs.get("ceil_mode"), None | Some(Attr::Int(0))),
                    "ceil-mode temporal average"
                );
                n.attrs
                    .entry("dilations".into())
                    .or_insert_with(|| Attr::Ints(vec![1]));
            }
            for k in ["kernel_shape", "strides", "dilations"] {
                let v = n.ints(k)?;
                ensure!(v.len() == 1 && v[0] > 0);
                n.attrs.insert(k.into(), Attr::Ints(vec![1, v[0]]));
            }
            if n.ints("dilations")?[1] != 1 {
                ensure!(n.op == "Conv", "dilated average pool");
                n.op = "DilatedConv".into();
            }
            let p = n.ints("pads")?;
            ensure!(p.len() == 2 && p.iter().all(|&n| n >= 0));
            n.attrs
                .insert("pads".into(), Attr::Ints(vec![0, p[0], 0, p[1]]));
        }
        if n.op == "MatMul"
            && let [_, name] = &n.ins[..]
            && let Some(w) = g.constants.get(name)
        {
            // ESP-DL runs a constant 2-D packed RHS as a bias-free 1x1 filter.
            if w.dims.len() == 2
                && matches!((w.dtype, n.text("quant_type")?), (3, "S8") | (5, "S16"))
                && !matches!(n.attrs.get("input1_layout"), Some(Attr::Text(s)) if s != "packed")
            {
                let filter = format!("{}.packed_filter", n.name);
                ensure!(!g.constants.contains_key(&filter) && !g.vals.contains_key(&filter));
                let mut w = w.clone();
                w.dims.splice(..0, [1, 1]);
                g.constants.insert(filter.clone(), w);
                n.ins[1] = filter;
                n.op = "Gemm".into();
            }
        }
        if matches!(
            n.op.as_str(),
            "Conv" | "DilatedConv" | "MaxPool" | "AveragePool"
        ) {
            if n.op == "Conv" && !n.attrs.contains_key("kernel_shape") {
                let w = n
                    .ins
                    .get(1)
                    .and_then(|v| g.constants.get(v))
                    .context("missing convolution weights")?;
                ensure!(w.dims.len() == 4, "expected a 2D convolution");
                n.attrs.insert(
                    "kernel_shape".into(),
                    Attr::Ints(vec![w.dims[0].try_into()?, w.dims[1].try_into()?]),
                );
            }
            if n.ints("kernel_shape")?.len() == 2 {
                n.attrs
                    .entry("dilations".into())
                    .or_insert_with(|| Attr::Ints(vec![1, 1]));
                n.attrs
                    .entry("pads".into())
                    .or_insert_with(|| Attr::Ints(vec![0; 4]));
                let pads = n.ints("pads")?;
                if pads.len() == 4 && pads[..2] != pads[2..] && (n.op != "AveragePool" || temporal)
                {
                    // Leave the symmetric part on the kernel, and explicitly
                    // materialize only the extra padding on either side.
                    let h = pads[0].min(pads[2]);
                    let w = pads[1].min(pads[3]);
                    ensure!(h >= 0 && w >= 0);
                    let extra = vec![pads[0] - h, pads[1] - w, pads[2] - h, pads[3] - w];
                    let input = n.ins.first().context("missing padded input")?.clone();
                    let padded = format!("{}.padded_input", n.name);
                    ensure!(!g.vals.contains_key(&padded) && !g.constants.contains_key(&padded));
                    let value = g.vals.get(&input).context("missing padding scale")?.clone();
                    g.vals.insert(padded.clone(), value);
                    nodes.push(Node {
                        name: padded.clone(),
                        op: "SpatialPad".into(),
                        ins: vec![input],
                        outs: vec![padded.clone()],
                        attrs: HashMap::from([
                            ("pads".into(), Attr::Ints(extra)),
                            (
                                "quant_type".into(),
                                Attr::Text(n.text("quant_type")?.into()),
                            ),
                            (
                                "value".into(),
                                Attr::Int(if n.op == "MaxPool" { -128 } else { 0 }),
                            ),
                        ]),
                    });
                    n.ins[0] = padded;
                    n.attrs.insert("pads".into(), Attr::Ints(vec![h, w, h, w]));
                }
            }
        }
        if n.op == "Conv" && n.ints("dilations")? != [1, 1] {
            super::dilation::lower(g, n, &mut nodes)?;
        } else {
            nodes.push(n);
        }
    }
    g.nodes = nodes;
    Ok(())
}

/// A private quantized sigmoid consumed by x * sigmoid(x) is a lookup
/// on x. Preserve both rounding boundaries using its exported byte table.
pub(super) fn fold_sigmoid_products(g: &mut Graph<'_>) -> Result<()> {
    let mut uses = HashMap::new();
    for name in g.nodes.iter().flat_map(|n| &n.ins).chain(&g.outputs) {
        *uses.entry(name.clone()).or_insert(0) += 1;
    }
    for n in std::mem::take(&mut g.nodes) {
        if n.op == "Mul"
            && let [a, b] = n.ins.as_slice()
            && let Some(prev) = g.nodes.last_mut()
            && prev.op == "Sigmoid"
            && let ([x], [sig], [out]) =
                (prev.ins.as_slice(), prev.outs.as_slice(), n.outs.as_slice())
            && ((a == sig && b == x) || (a == x && b == sig))
            && uses[sig] == 1
            && [x, sig, out]
                .iter()
                .all(|k| g.vals.get(*k).is_some_and(|v| v.dtype == 3))
        {
            let shift = g.vals[out]
                .exp
                .checked_sub(g.vals[x].exp)
                .and_then(|s| s.checked_sub(g.vals[sig].exp))
                .context("sigmoid product shift")?;
            prev.op = "SigmoidProduct".into();
            prev.attrs
                .insert("shift".into(), Attr::Int(i64::from(shift)));
            prev.outs = n.outs;
        } else {
            g.nodes.push(n);
        }
    }
    Ok(())
}
