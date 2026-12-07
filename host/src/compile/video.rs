//! Fixed-shape NCTHW video stem. Only collapse private tensors when every
//! operator has the exact geometry implemented by the target kernel.
use super::*;

fn geometry(n: &Node, pool: bool) -> bool {
    let stride = if pool { [2, 2, 2] } else { [1, 2, 2] };
    let vector = |name: &str, v: &[i64]| n.attrs.iter().any(|a| a.name == name && a.ints == v);
    n.domain.is_empty()
        && n.output.len() == 1
        && n.kind == if pool { "MaxPool" } else { "Conv" }
        && (if pool {
            n.input.len() == 1
        } else {
            matches!(n.input.len(), 2 | 3)
        })
        && vector("pads", &[1; 6])
        && vector("strides", &stride)
        && (!pool || vector("kernel_shape", &[3; 3]))
        && n.attrs.iter().all(|a| match a.name.as_str() {
            "pads" => a.ints == [1; 6],
            "strides" => a.ints == stride,
            "kernel_shape" => a.ints == [3; 3],
            "auto_pad" => a.string == b"NOTSET",
            "dilations" => a.ints == [1; 3],
            "group" if !pool => a.int == 1,
            "ceil_mode" | "storage_order" if pool => a.int == 0,
            _ => false,
        })
}

pub(super) fn node(
    nodes: &[Node],
    uses: &HashMap<&String, usize>,
    compact: bool,
) -> Option<(Node, usize)> {
    let conv = nodes.first()?;
    if !geometry(conv, false) {
        return None;
    }
    let mut n = conv.clone();
    n.kind = "NomiVideoConv".into();
    n.attrs.clear();
    let Some(relu) = nodes.get(1).filter(|r| {
        r.kind == "Relu"
            && r.domain.is_empty()
            && r.attrs.is_empty()
            && r.input == conv.output
            && r.output.len() == 1
            && uses.get(&conv.output[0]) == Some(&1)
    }) else {
        return Some((n, 1));
    };
    n.kind = "NomiVideoRelu".into();
    n.output.clone_from(&relu.output);
    if compact
        && let Some(pool) = nodes.get(2).filter(|p| {
            geometry(p, true) && p.input == relu.output && uses.get(&relu.output[0]) == Some(&1)
        })
    {
        n.kind = "NomiVideoReluPool".into();
        n.output.clone_from(&pool.output);
        Some((n, 3))
    } else {
        Some((n, 2))
    }
}

pub(super) fn lower(c: &mut Compiler<'_>, n: &Node) -> Result<()> {
    let x = &n.input[0];
    let y = &n.output[0];
    let s = c
        .layout
        .shapes
        .get(x)
        .context("missing video input shape")?;
    let &[1, channels, t, h, w] = s.as_slice() else {
        bail!("expected batch-one NCTHW video input")
    };
    let cthw = [channels, t, h, w];
    let src = *c.layout.spans.get(x).context("missing video input span")?;
    let dst = c.layout.spans[y];
    if n.kind == "MaxPool" {
        ensure!(geometry(n, true), "unsupported video pool geometry");
        ensure!(
            c.layout.shapes[y] == [1, channels, t.div_ceil(2), h.div_ceil(2), w.div_ceil(2)],
            "video pool output shape"
        );
        c.ops.push(Op::VideoPool { src, dst, cthw });
    } else {
        let kernel = c
            .constants
            .get(n.input[1].as_str())
            .context("video weights")?;
        let &[oc, ic, 3, 3, 3] = kernel.dims.as_slice() else {
            bail!("expected [output, input, 3, 3, 3] weights")
        };
        let oc = u32::try_from(oc)?;
        ensure!(oc > 0 && ic == i64::from(channels), "video weight shape");
        let pool = n.kind == "NomiVideoReluPool";
        let shape = [t, h.div_ceil(2), w.div_ceil(2)];
        let [ot, oh, ow] = if pool {
            shape.map(|v| v.div_ceil(2))
        } else {
            shape
        };
        ensure!(
            c.layout.shapes[y] == [1, oc, ot, oh, ow],
            "video conv output shape"
        );
        let weights = c.weight(&n.input[1])?;
        let bias = if let Some(name) = n.input.get(2).filter(|s| !s.is_empty()) {
            ensure!(
                c.constants.get(name.as_str()).context("video bias")?.dims == [i64::from(oc)],
                "video bias shape"
            );
            c.weight(name)?
        } else {
            let start = u32::try_from(c.weights.len())?;
            let end = start.checked_add(oc).context("video bias size")?;
            c.weights.resize(end as usize, 0.);
            Span { start, len: oc }
        };
        if src.len == 0 {
            ensure!(pool, "streamed video needs a fused pool");
            c.ops.push(Op::InputVideoPool {
                cthw,
                weights,
                bias,
                dst,
                scratch: c.layout.input_scratch.context("video frame workspace")?.0,
            });
            return Ok(());
        }
        c.ops.push(Op::VideoConv {
            src,
            dst,
            cthw,
            weights,
            bias,
            relu: n.kind != "NomiVideoConv",
            pool,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::{Attr, Value};

    #[test]
    fn only_absorb_unobservable_edges_and_matching_pool_geometry() {
        fn op(kind: &str, inputs: &[&str], output: &str, attrs: &[(&str, &[i64])]) -> Node {
            Node {
                kind: kind.into(),
                input: inputs.iter().map(|s| s.to_string()).collect(),
                output: vec![output.into()],
                attrs: attrs
                    .iter()
                    .map(|(k, v)| Attr {
                        name: k.to_string(),
                        ints: v.to_vec(),
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            }
        }
        let mut g = Graph {
            nodes: vec![
                op(
                    "Conv",
                    &["clip", "weight"],
                    "c",
                    &[("pads", &[1; 6]), ("strides", &[1, 2, 2])],
                ),
                op("Relu", &["c"], "r", &[]),
                op(
                    "MaxPool",
                    &["r"],
                    "p",
                    &[
                        ("kernel_shape", &[3; 3]),
                        ("strides", &[2; 3]),
                        ("pads", &[1; 6]),
                    ],
                ),
            ],
            ..Default::default()
        };
        let kinds = |g: &Graph, mode| {
            fused_nodes(g, mode)
                .into_iter()
                .map(|(n, _)| n.kind)
                .collect::<Vec<_>>()
        };
        assert_eq!(kinds(&g, Mode::Compact), ["NomiVideoReluPool"]);
        assert_eq!(kinds(&g, Mode::Standard), ["NomiVideoRelu", "MaxPool"]);
        g.outputs.push(Value {
            name: "r".into(),
            ..Default::default()
        });
        assert_eq!(kinds(&g, Mode::Compact), ["NomiVideoRelu", "MaxPool"]);
        g.outputs[0].name = "c".into();
        assert_eq!(
            kinds(&g, Mode::Compact),
            ["NomiVideoConv", "Relu", "MaxPool"]
        );
        g.outputs.clear();
        g.nodes[2].attrs.push(Attr {
            name: "ceil_mode".into(),
            int: 1,
            ..Default::default()
        });
        assert_eq!(kinds(&g, Mode::Compact), ["NomiVideoRelu", "MaxPool"]);
    }
}
