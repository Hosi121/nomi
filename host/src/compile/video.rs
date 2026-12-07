//! Fixed-shape NCTHW convolutions and video stem. Only collapse private tensors when every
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
    initializers: &[Tensor],
    uses: &HashMap<&String, usize>,
    compact: bool,
) -> Option<(Node, usize)> {
    let conv = nodes.first()?;
    if !geometry(conv, false) {
        return None;
    }
    // ONNX can omit kernel_shape. Padding and stride alone do not identify
    // a 3x3x3 stem: other filters may still lower to an ordinary 2D kernel.
    let filter = initializers.iter().find(|w| w.name == conv.input[1])?;
    if !matches!(filter.dims.as_slice(), [_, _, 3, 3, 3]) {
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

fn bias(c: &mut Compiler<'_>, n: &Node, oc: u32) -> Result<Span> {
    if let Some(name) = n.input.get(2).filter(|s| !s.is_empty()) {
        ensure!(
            c.constants.get(name.as_str()).context("video bias")?.dims == [i64::from(oc)],
            "video bias shape"
        );
        c.weight(name)
    } else {
        let start = u32::try_from(c.weights.len())?;
        let end = start.checked_add(oc).context("video bias size")?;
        c.weights.resize(end as usize, 0.);
        Ok(Span { start, len: oc })
    }
}

/// A single output time can fold all real frames into the input-channel axis.
/// Pointwise convolutions that preserve time instead flatten T and H.
pub(super) fn planar_conv(c: &mut Compiler<'_>, n: &Node, silu: bool) -> Result<()> {
    ensure!(matches!(n.input.len(), 2 | 3) && n.output.len() == 1);
    let x = &n.input[0];
    let w = &n.input[1];
    let y = &n.output[0];
    let &[1, ic, t, h, width] = c.layout.shapes[x].as_slice() else {
        bail!("expected batch-one NCTHW");
    };
    let src = *c.layout.spans.get(x).context("video input storage")?;
    let dst = c.layout.spans[y];
    let filter = c
        .constants
        .get(w.as_str())
        .context("constant video weights")?;
    let &[oc, per_group, kt, kh, kw] = filter.dims.as_slice() else {
        bail!("expected [output, input/group, time, height, width] video weights");
    };
    let oc = u32::try_from(oc)?;
    let attr = |name: &str| n.attrs.iter().find(|a| a.name == name);
    let vector = |name: &str, default: &[i64]| {
        attr(name).map_or_else(|| default.to_vec(), |a| a.ints.clone())
    };
    let pads = vector("pads", &[0; 6]);
    let strides = vector("strides", &[1; 3]);
    ensure!(
        kt > 0
            && kh > 0
            && kw > 0
            && vector("kernel_shape", &[kt, kh, kw]) == [kt, kh, kw]
            && vector("dilations", &[1; 3]) == [1; 3]
            && attr("auto_pad").is_none_or(|a| a.string == b"NOTSET")
            && pads.len() == 6
            && pads[..3] == pads[3..]
            && strides.len() == 3
            && strides.iter().all(|s| *s > 0),
        "unsupported video convolution geometry"
    );
    let groups = u32::try_from(attr("group").map_or(1, |a| a.int))?;
    ensure!(groups > 0 && ic.is_multiple_of(groups) && i64::from(ic / groups) == per_group);
    let pointwise = kt == 1 && kh == 1 && kw == 1 && pads == [0; 6] && strides == [1; 3];
    let kt = u32::try_from(kt)?;
    let tp = u32::try_from(pads[0])?;
    // A multi-time depthwise window cannot be flattened to a single CHW
    // convolution without crossing frame boundaries. Keep the NCTHW strides.
    if kt == 3
        && kh == 3
        && kw == 3
        && groups == ic
        && oc == ic
        && pads == [1; 6]
        && matches!(strides.as_slice(), [1, 1, 1] | [2, 2, 2])
        && t.div_ceil(strides[0] as u32) > 1
    {
        let stride = strides[0] as u32;
        ensure!(
            c.layout.shapes[y]
                == [
                    1,
                    oc,
                    t.div_ceil(stride),
                    h.div_ceil(stride),
                    width.div_ceil(stride)
                ],
            "video depthwise output shape"
        );
        let weights = c.weight(w)?;
        let bias = bias(c, n, oc)?;
        c.ops.push(Op::VideoDepthwise {
            src,
            dst,
            cthw: [ic, t, h, width],
            weights,
            bias,
            stride,
            silu,
        });
        return Ok(());
    }
    let (chw, output_time) = if pointwise {
        (
            [ic, t.checked_mul(h).context("video plane height")?, width],
            t,
        )
    } else {
        // Output time zero visits tap tp+i for input frame i. Restrict the
        // reduction to windows containing every real frame so no fabricated
        // zero weight is applied to an unused (possibly non-finite) sample.
        ensure!(
            u64::from(tp) + u64::from(t) <= u64::from(kt)
                && (u64::from(t) + 2 * u64::from(tp))
                    .checked_sub(u64::from(kt))
                    .is_some_and(|span| span < strides[0] as u64),
            "temporal convolution requires a single full window or a pointwise filter"
        );
        (
            [ic.checked_mul(t).context("video input channels")?, h, width],
            1,
        )
    };
    let kernel = [u32::try_from(kh)?, u32::try_from(kw)?];
    let stride = [u32::try_from(strides[1])?, u32::try_from(strides[2])?];
    let pad = [u32::try_from(pads[1])?, u32::try_from(pads[2])?];
    let spec = nomi::conv::Conv2d::new(
        nomi::Image {
            channels: chw[0] as usize,
            height: chw[1] as usize,
            width: width as usize,
        },
        oc as usize,
        kernel.map(|v| v as usize),
        stride.map(|v| v as usize),
        pad.map(|v| v as usize),
        groups as usize,
    )
    .map_err(|e| anyhow!("video convolution: {e:?}"))?;
    let out = spec.output();
    ensure!(
        c.layout.shapes[y]
            == [
                1,
                oc,
                output_time,
                u32::try_from(out.height)? / output_time,
                u32::try_from(out.width)?
            ],
        "video output shape"
    );
    let weights = if pointwise || (kt == t && tp == 0) {
        c.weight(w)?
    } else {
        let plane = elements(&kernel)? as usize;
        let taps = filter.f32s()?;
        let start = u32::try_from(c.weights.len())?;
        for temporal in taps.chunks_exact(kt as usize * plane) {
            c.weights.extend_from_slice(
                &temporal[tp as usize * plane..(tp as usize + t as usize) * plane],
            );
        }
        Span {
            start,
            len: u32::try_from(c.weights.len())? - start,
        }
    };
    let bias = bias(c, n, oc)?;
    c.ops.push(Op::Conv {
        src,
        dst,
        chw,
        weights,
        bias,
        kernel,
        stride,
        pad,
        groups,
        silu,
    });
    Ok(())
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
        let bias = bias(c, n, oc)?;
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

    // Exercise the public pack compiler and runtime so that the selected temporal
    // taps, contiguous layout and channel permutation are checked together.
    fn tensor(name: &str, dims: &[i64]) -> Value {
        Value {
            name: name.into(),
            ty: Some(onnx::Type {
                tensor: Some(onnx::TensorType {
                    elem: 1,
                    shape: Some(onnx::Shape {
                        dims: dims
                            .iter()
                            .map(|&size| onnx::Dim { size: Some(size) })
                            .collect(),
                    }),
                }),
            }),
        }
    }

    #[test]
    fn singleton_time_convolution_then_channel_interleave() {
        let shape = [1, 2, 1, 3, 2];
        let mut graph = Graph {
            inputs: vec![tensor("x", &shape)],
            values: vec![tensor("filtered", &shape), tensor("groups", &[1, 2, 3, 2])],
            outputs: vec![tensor("y", &[1, 3, 2, 2])],
            initializers: vec![
                Tensor {
                    name: "w".into(),
                    dtype: 1,
                    dims: vec![2, 1, 3, 1, 1],
                    floats: vec![19., 2., 7., 17., -3., 11.],
                    ..Default::default()
                },
                Tensor {
                    name: "shape".into(),
                    dtype: 7,
                    dims: vec![4],
                    ints: vec![1, 2, 3, 2],
                    ..Default::default()
                },
            ],
            nodes: vec![
                Node {
                    kind: "Conv".into(),
                    input: vec!["x".into(), "w".into()],
                    output: vec!["filtered".into()],
                    attrs: vec![
                        Attr {
                            name: "group".into(),
                            int: 2,
                            ..Default::default()
                        },
                        Attr {
                            name: "pads".into(),
                            ints: vec![1, 0, 0, 1, 0, 0],
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                },
                Node {
                    kind: "Reshape".into(),
                    input: vec!["filtered".into(), "shape".into()],
                    output: vec!["groups".into()],
                    ..Default::default()
                },
                Node {
                    kind: "Transpose".into(),
                    input: vec!["groups".into()],
                    output: vec!["y".into()],
                    attrs: vec![Attr {
                        name: "perm".into(),
                        ints: vec![0, 2, 1, 3],
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ],
        };
        let compile_block = |g: &Graph| {
            compile(
                onnx::Model {
                    graph: Some(g.clone()),
                    opset: vec![onnx::Opset {
                        domain: String::new(),
                        version: 13,
                    }],
                },
                Mode::Compact,
                None,
            )
        };
        let run = |g: &Graph| {
            let bytes = compile_block(g).unwrap();
            let model = nomi::graph::Model::load(&bytes).unwrap();
            let mut arena = vec![0.; model.arena_elements()];
            for (i, v) in model.input_mut(&mut arena).unwrap().iter_mut().enumerate() {
                *v = i as f32;
            }
            model.run(&mut arena).unwrap();
            model.output(0).unwrap().read(&arena).unwrap().to_vec()
        };
        assert_eq!(
            run(&graph),
            [0., 2., -18., -21., 4., 6., -24., -27., 8., 10., -30., -33.]
        );
        graph.inputs[0] = tensor("x", &[1, 2, 2, 3, 2]);
        assert!(compile_block(&graph).is_err());
        graph.nodes[0].attrs.push(Attr {
            name: "strides".into(),
            ints: vec![2, 1, 1],
            ..Default::default()
        });
        assert_eq!(
            run(&graph),
            [
                42., 51., 162., 170., 60., 69., 178., 186., 78., 87., 194., 202.
            ]
        );
    }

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
            initializers: vec![Tensor {
                name: "weight".into(),
                dims: vec![6, 4, 3, 3, 3],
                ..Default::default()
            }],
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
        g.initializers[0].dims[3] = 2;
        assert_eq!(kinds(&g, Mode::Compact), ["Conv", "Relu", "MaxPool"]);
    }
}

#[cfg(test)]
mod window_tests;
