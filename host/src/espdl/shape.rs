use super::reader::{Graph, Node};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;

pub(super) fn axis(a: i64, rank: usize) -> Result<usize> {
    let i = if a < 0 { a + rank as i64 } else { a };
    ensure!((0..rank as i64).contains(&i));
    Ok(i as usize)
}
pub(super) fn elems(d: &[usize]) -> Result<usize> {
    d.iter().try_fold(1usize, |n, &v| {
        ensure!(v > 0);
        n.checked_mul(v).context("shape overflow")
    })
}
pub(super) fn strides(d: &[usize]) -> Result<Vec<usize>> {
    (0..d.len()).map(|i| elems(&d[i + 1..])).collect()
}
pub(super) fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for shape in [a, b] {
        for (v, &d) in out[rank - shape.len()..].iter_mut().zip(shape) {
            ensure!(
                *v == 1 || d == 1 || *v == d,
                "incompatible broadcast dimensions"
            );
            *v = (*v).max(d);
        }
    }
    Ok(out)
}

pub(super) fn slice_bound(index: i64, extent: usize) -> usize {
    // Exporters use INT64_MAX for an open upper bound, including on
    // 32-bit hosts. Clamp to the axis before converting to a byte offset.
    let amount = usize::try_from(index.unsigned_abs()).unwrap_or(usize::MAX);
    if index < 0 {
        extent.saturating_sub(amount)
    } else {
        extent.min(amount)
    }
}

pub(super) fn slice_axes(g: &Graph<'_>, n: &Node, count: usize) -> Result<Vec<i64>> {
    match n.ins.get(3).filter(|s| !s.is_empty()) {
        Some(name) => g
            .constants
            .get(name)
            .context("nonconstant slice axes")?
            .ints(),
        None => Ok((0..i64::try_from(count)?).collect()),
    }
}
pub(super) fn geometry(n: &Node) -> Result<([usize; 2], [usize; 2], [usize; 2])> {
    let k = n.ints("kernel_shape")?;
    let s = n.ints("strides")?;
    let p = n.ints("pads")?;
    ensure!(
        k.len() == 2
            && s.len() == 2
            && p.len() == 4
            && p[..2] == p[2..]
            && (n.ints("dilations")? == [1, 1]
                || (n.op == "DilatedConv" && matches!(n.ints("dilations")?,[1,d] if *d>0)))
    );
    Ok((
        [k[0].try_into()?, k[1].try_into()?],
        [s[0].try_into()?, s[1].try_into()?],
        [p[0].try_into()?, p[1].try_into()?],
    ))
}

pub(super) fn infer(g: &Graph<'_>) -> Result<HashMap<String, Vec<usize>>> {
    let input = g.vals.get(&g.input).context("missing input")?;
    ensure!(
        matches!(input.dtype, 3 | 5)
            && (1..=5).contains(&input.dims.len())
            && elems(&input.dims)? <= u32::MAX as usize
    );
    let mut shapes = HashMap::from([(g.input.clone(), input.dims.clone())]);
    for n in &g.nodes {
        let result = (|| -> Result<Vec<Vec<usize>>> {
            let quant = n.text("quant_type")?;
            let byte_requant = n.op == "RequantizeLinear"
                && quant == "F32"
                && n.ins
                    .first()
                    .and_then(|v| g.vals.get(v))
                    .is_some_and(|v| v.dtype == 3)
                && n.outs
                    .first()
                    .and_then(|v| g.vals.get(v))
                    .is_some_and(|v| v.dtype == 3);
            ensure!(
                matches!(quant, "S8" | "S16" | "W8A16")
                    || byte_requant
                    || (quant == "F32"
                        && n.op == "QuantizeLinear"
                        && n.outs
                            .first()
                            .and_then(|v| g.vals.get(v))
                            .is_some_and(|v| v.dtype == 3)),
                "unsupported {quant} computation"
            );
            let name = n.ins.first().context("missing input")?;
            let x = shapes.get(name).context("undefined input")?;
            let constant = |i: usize| {
                g.constants
                    .get(n.ins.get(i).context("missing constant input")?)
                    .context("expected constant")
            };
            let rhs = || {
                shapes
                    .get(n.ins.get(1).context("missing second input")?)
                    .context("undefined second input")
            };
            let mut y = x.clone();
            match n.op.as_str() {
                "StreamingCache" => {
                    ensure!(
                        n.ins.len() == 1
                            && n.outs.len() == 1
                            && matches!(x.as_slice(), [1, _, _])
                            && axis(n.int("frame_axis")?, 3)? == 1,
                        "expected NWC temporal cache"
                    );
                    let a = &g.vals[name];
                    let b = &g.vals[&n.outs[0]];
                    ensure!(
                        matches!(a.dtype, 3 | 5) && a.dtype == b.dtype && a.exp == b.exp,
                        "temporal cache changes quantization"
                    );
                    let history: usize = n
                        .int("window_size")?
                        .checked_sub(1)
                        .context("cache window")?
                        .try_into()?;
                    y[1] = x[1].checked_add(history).context("temporal cache extent")?;
                }
                "Conv" | "DilatedConv" | "MaxPool" | "AveragePool" => {
                    ensure!(
                        x[0] == 1
                            && (x.len() == 4
                                || (matches!(
                                    n.op.as_str(),
                                    "Conv" | "DilatedConv" | "AveragePool"
                                ) && x.len() == 3))
                    );
                    let (height, width, channels) = if x.len() == 4 {
                        (x[1], x[2], x[3])
                    } else {
                        (1, x[1], x[2])
                    };
                    let (k, s, p) = geometry(n)?;
                    if n.op == "MaxPool" {
                        let ceil = n.int_or("ceil_mode", 0)?;
                        ensure!(matches!(ceil, 0 | 1), "invalid ceil_mode");
                        if ceil == 1 {
                            for (i, size) in [height, width].into_iter().enumerate() {
                                let span = p[i]
                                    .checked_mul(2)
                                    .and_then(|pad| size.checked_add(pad))
                                    .and_then(|padded| padded.checked_sub(k[i]))
                                    .context("invalid max pool window")?;
                                // The ordinary kernel already includes the last
                                // window when it ends exactly at the boundary.
                                ensure!(
                                    s[i] != 0 && p[i] < k[i] && span % s[i] == 0,
                                    "ceil-mode max pool needs a partial final window"
                                );
                            }
                        }
                    }
                    if x.len() == 3 {
                        ensure!(
                            k[0] == 1 && s[0] == 1 && p[0] == 0,
                            "invalid temporal geometry"
                        );
                    }
                    let (oc, groups) = if matches!(n.op.as_str(), "Conv" | "DilatedConv") {
                        let w = constant(1)?;
                        ensure!(w.dims.len() == 4);
                        let groups = usize::try_from(n.int("group")?)?;
                        (if groups == 1 { w.dims[3] } else { channels }, groups)
                    } else {
                        (channels, channels)
                    };
                    let mut k = k;
                    if n.op == "DilatedConv" {
                        k[1] = k[1]
                            .checked_sub(1)
                            .and_then(|v| {
                                v.checked_mul(usize::try_from(n.ints("dilations").ok()?[1]).ok()?)
                            })
                            .and_then(|v| v.checked_add(1))
                            .context("dilated kernel")?;
                    }
                    let c = nomi::conv::Conv2d::new(
                        nomi::Image {
                            channels,
                            height,
                            width,
                        },
                        oc,
                        k,
                        s,
                        p,
                        groups,
                    )
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                    y = if x.len() == 3 {
                        vec![1, c.output().width, oc]
                    } else {
                        vec![1, c.output().height, c.output().width, oc]
                    };
                }
                "ProposalIndices" => {
                    let k: usize = n.int("topk")?.try_into()?;
                    ensure!(
                        x.len() == 3 && x[0] == 1 && k > 0 && k <= x[1] && g.vals[name].dtype == 3
                    );
                    y = vec![k];
                }
                "ProposalGather" => {
                    let b = if let Ok(t) = constant(1) {
                        &t.dims
                    } else {
                        rhs()?
                    };
                    ensure!(x.len() == 1 && b.len() == 3 && b[0] == 1);
                    y = vec![1, x[0], b[2]];
                }
                "TopKValues" => {
                    let k = constant(1)?.ints()?;
                    let a = axis(n.int("axis")?, x.len())?;
                    ensure!(
                        a + 1 == x.len()
                            && k.len() == 1
                            && n.int("largest")? == 1
                            && n.int("sorted")? == 1
                            && k[0] > 0
                            && k[0] <= x[a] as i64
                    );
                    y[a] = k[0] as usize;
                }
                "MSDeformableAttention" => {
                    ensure!(n.ins.len() == 3 && x.len() == 4 && x[0] == 1);
                    let loc = rhs()?;
                    let probs = shapes.get(&n.ins[2]).context("deformable probabilities")?;
                    ensure!(
                        loc.len() == 5
                            && loc[0] == 1
                            && loc[4] == 2
                            && probs == &loc[..4]
                            && x[2] == loc[2]
                    );
                    let levels = n.ints("spatial_shapes")?;
                    let points = n.ints("num_points_list")?;
                    ensure!(
                        levels.len() == 6
                            && points.len() == 3
                            && levels.iter().chain(points).all(|&v| v > 0 && v <= 65535)
                    );
                    ensure!(
                        levels.chunks_exact(2).map(|p| p[0] * p[1]).sum::<i64>() == x[1] as i64
                            && points.iter().sum::<i64>() == loc[3] as i64
                    );
                    y = vec![1, loc[1], elems(&x[2..])?];
                }
                "GatedLayerNorm" => {
                    ensure!(n.ins.len() == 5 && x.len() == 3 && x[0] == 1);
                    let a = rhs()?;
                    ensure!(
                        a.len() == 3
                            && a[..2] == x[..2]
                            && a[2].checked_mul(2) == Some(x[2])
                            && shapes.get(&n.ins[2]) == Some(a)
                    );
                    for i in [3, 4] {
                        ensure!(constant(i)?.dims == [a[2]] && constant(i)?.dtype == 5);
                    }
                    y = a.clone();
                }
                "DFineBoxDecode" => {
                    ensure!(
                        n.ins.len() == 3
                            && x.last() == Some(&4)
                            && rhs()? == x
                            && constant(2)?.floats()?.len() == 1
                    );
                }
                "Attention" => {
                    ensure!(
                        x.len() == 4
                            && x[0] == 1
                            && n.ins.len() == 3
                            && n.ins[1..].iter().all(|v| shapes.get(v) == Some(x))
                    );
                }
                "LayerNormalization" => {
                    ensure!(n.ins.len() == 3 && axis(n.int("axis")?, x.len())? == x.len() - 1);
                    let channels = *x.last().context("missing channels")?;
                    for t in [constant(1)?, constant(2)?] {
                        ensure!(
                            t.dims == [channels]
                                && t.exp.len() == 1
                                && t.dtype == g.vals[name].dtype
                        );
                    }
                }
                "RotaryEmbedding" => {
                    ensure!(
                        x.len() == 4 && x[0] == 1 && x[3].is_multiple_of(2) && n.ins.len() == 3
                    );
                    for t in [constant(1)?, constant(2)?] {
                        ensure!(t.dims == [1, x[2], x[3] / 2] && t.dtype == 5 && t.exp.len() == 1);
                    }
                }
                "Gemm" => {
                    let w = constant(1)?;
                    ensure!(
                        w.dims.len() == 4 && w.dims[..2] == [1, 1] && x.last() == Some(&w.dims[2])
                    );
                    for key in ["transA", "transB"] {
                        if n.attrs.contains_key(key) {
                            ensure!(n.int(key)? == 0);
                        }
                    }
                    for key in ["alpha", "beta"] {
                        if let Some(v) = n.attrs.get(key) {
                            ensure!(matches!(v, super::reader::Attr::Float(1.0)));
                        }
                    }
                    *y.last_mut().context("empty Gemm input")? = w.dims[3];
                }
                "Flatten" => {
                    let rank = x.len() as i64;
                    let a = n.int("axis")?;
                    ensure!((-rank..=rank).contains(&a));
                    let a = if a < 0 { a + rank } else { a } as usize;
                    y = vec![elems(&x[..a])?, elems(&x[a..])?];
                }
                "Unsqueeze" => {
                    let axes = constant(1)?.ints()?;
                    let rank = axes.len() + x.len();
                    ensure!(rank <= 5);
                    let mut insert = vec![false; rank];
                    for v in axes {
                        let index = axis(v, rank)?;
                        ensure!(!insert[index]);
                        insert[index] = true;
                    }
                    let mut dims = x.iter();
                    y = insert
                        .into_iter()
                        .map(|extra| if extra { 1 } else { *dims.next().unwrap() })
                        .collect();
                }
                "Squeeze" => {
                    let axes = constant(1)?
                        .ints()?
                        .into_iter()
                        .map(|a| axis(a, x.len()))
                        .collect::<Result<Vec<_>>>()?;
                    y = x
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &d)| (d != 1 || !axes.contains(&i)).then_some(d))
                        .collect();
                }
                "GatherPhases" | "ScatterPhases" => super::dilation::infer(n, &mut y)?,
                "SpatialPad" => {
                    let p = n.ints("pads")?;
                    ensure!(p.len() == 4);
                    ensure!(x.len() == 4 || (x.len() == 3 && p[0] == 0 && p[2] == 0));
                    // NWC omits height. Walk from width back to height.
                    for (i, axis) in (0..2).rev().zip((1..x.len() - 1).rev()) {
                        y[axis] = x[axis]
                            .checked_add(p[i].try_into()?)
                            .and_then(|v| v.checked_add(usize::try_from(p[i + 2]).ok()?))
                            .context("padded extent")?;
                    }
                }
                "GlobalAveragePool" | "ReduceMean" => {
                    let axes = if n.op == "ReduceMean" {
                        constant(1)?
                            .ints()?
                            .into_iter()
                            .map(|a| axis(a, x.len()))
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        ensure!(matches!(x.len(), 3 | 4) && x[0] == 1);
                        (1..x.len() - 1).collect()
                    };
                    ensure!(
                        !axes.is_empty() && (axes.len() == 1 || axes == [1, 2]),
                        "unsupported reduction axes"
                    );
                    let keep = n.op != "ReduceMean" || n.int("keepdims")? != 0;
                    y = x
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &d)| {
                            if axes.contains(&i) {
                                keep.then_some(1)
                            } else {
                                Some(d)
                            }
                        })
                        .collect();
                }
                "PRelu" => {
                    let a = constant(1)?;
                    ensure!(
                        a.dtype == 3
                            && a.exp.len() == 1
                            && (a.raw.len() == 1 || Some(&a.raw.len()) == x.last())
                    );
                }
                "InsertZeros" => {
                    ensure!(n.ins.len() == 1 && n.outs.len() == 1);
                    let input = g
                        .vals
                        .get(name)
                        .context("missing InsertZeros input scale")?;
                    let output = g
                        .vals
                        .get(&n.outs[0])
                        .context("missing InsertZeros output scale")?;
                    ensure!(
                        input.dtype == 3 && output.dtype == 3,
                        "InsertZeros requires INT8 tensors"
                    );
                    let (stride, pad) = super::insert_zeros::geometry(n, x.len())?;
                    for (i, (&step, &extra)) in stride.iter().zip(&pad).enumerate() {
                        y[i + 1] = (x[i + 1] - 1)
                            .checked_mul(step)
                            .and_then(|v| v.checked_add(1))
                            .and_then(|v| v.checked_add(extra))
                            .context("InsertZeros shape overflow")?;
                    }
                }
                "Sqrt" | "Swish" | "Gelu" | "HardSwish" | "HardSigmoid" | "Sigmoid"
                | "LeakyRelu" | "LUT" => {
                    ensure!(
                        g.constants.contains_key(n.text("lut")?),
                        "undefined INT8 lookup table"
                    );
                }
                "InverseSigmoid" | "Clip" | "Relu" | "RequantizeLinear" | "QuantizeLinear"
                | "Softmax" => {}
                "Add" | "Sub" | "Div" | "Mul" => {
                    let b = if let Ok(t) = constant(1) {
                        &t.dims
                    } else {
                        rhs()?
                    };
                    y = broadcast(x, b)?;
                }
                "Split" => {
                    let a = axis(n.int("axis")?, x.len())?;
                    let mut result = vec![];
                    let mut size = 0usize;
                    for dim in constant(1)?.ints()? {
                        let mut part = x.clone();
                        part[a] = usize::try_from(dim)?;
                        size = size.checked_add(part[a]).context("split size")?;
                        result.push(part);
                    }
                    ensure!(size == x[a]);
                    return Ok(result);
                }
                "Concat" => {
                    let a = axis(n.int("axis")?, x.len())?;
                    y[a] = 0;
                    for v in &n.ins {
                        let part = shapes.get(v).context("missing concat input")?;
                        ensure!(
                            part.len() == x.len()
                                && part[..a] == x[..a]
                                && part[a + 1..] == x[a + 1..]
                        );
                        y[a] = y[a].checked_add(part[a]).context("concat overflow")?;
                    }
                }
                "Reshape" => {
                    let dims = constant(1)?.ints()?;
                    let mut unknown = None;
                    y = vec![];
                    for (i, v) in dims.into_iter().enumerate() {
                        y.push(match v {
                            -1 => {
                                ensure!(unknown.replace(i).is_none());
                                1
                            }
                            0 => *x.get(i).context("reshape zero axis")?,
                            v => usize::try_from(v)?,
                        });
                    }
                    if let Some(i) = unknown {
                        y[i] = elems(x)? / elems(&y)?;
                    }
                    ensure!(elems(x)? == elems(&y)?);
                }
                "Transpose" => {
                    let perm = n.ints("perm")?;
                    ensure!(perm.len() == x.len());
                    let mut seen = vec![false; x.len()];
                    y = vec![];
                    for &i in perm {
                        let a = axis(i, x.len())?;
                        ensure!(!seen[a]);
                        seen[a] = true;
                        y.push(x[a]);
                    }
                }
                "Slice" => {
                    ensure!((3..=5).contains(&n.ins.len()), "invalid Slice input count");
                    let starts = constant(1)?.ints()?;
                    let ends = constant(2)?.ints()?;
                    let axes = slice_axes(g, n, starts.len())?;
                    let steps = if n.ins.get(4).is_some_and(|s| !s.is_empty()) {
                        constant(4)?.ints()?
                    } else {
                        vec![1; starts.len()]
                    };
                    ensure!(
                        starts.len() == ends.len()
                            && ends.len() == axes.len()
                            && axes.len() == steps.len()
                    );
                    let mut seen = vec![false; x.len()];
                    for j in 0..starts.len() {
                        let a = axis(axes[j], x.len())?;
                        ensure!(
                            steps[j] == 1 && !seen[a],
                            "non-unit step or repeated slice axis"
                        );
                        seen[a] = true;
                        let start = slice_bound(starts[j], x[a]);
                        let end = slice_bound(ends[j], x[a]);
                        ensure!(start < end);
                        y[a] = end - start;
                    }
                }
                "MatMul" => {
                    let b = rhs()?;
                    let rank = x.len();
                    ensure!(
                        rank >= 2
                            && b.len() == rank
                            && x[..rank - 2] == b[..rank - 2]
                            && x[rank - 1] == b[rank - 2]
                    );
                    y[rank - 1] = b[rank - 1];
                }
                "Resize" if n.text("mode")? == "linear" => {
                    ensure!(
                        x.len() == 4
                            && x[0] == 1
                            && matches!(
                                n.text("coordinate_transformation_mode")?,
                                "half_pixel" | "pytorch_half_pixel"
                            )
                            && n.int_or("antialias", 0)? == 0
                    );
                    let sizes = constant(3)?.ints()?;
                    ensure!(sizes.len() == 4);
                    y[1] = sizes[2].try_into()?;
                    y[2] = sizes[3].try_into()?;
                }
                "Resize" => {
                    ensure!(
                        x.len() == 4
                            && n.text("mode")? == "nearest"
                            && n.text("nearest_mode")? == "floor"
                            && n.text("coordinate_transformation_mode")? == "asymmetric"
                    );
                    let scales = if let Ok(t) = constant(3) {
                        let sizes = t.ints()?;
                        ensure!(sizes.len() == 4 && sizes[2] > 0 && sizes[3] > 0);
                        vec![
                            1.,
                            1.,
                            sizes[2] as f32 / x[1] as f32,
                            sizes[3] as f32 / x[2] as f32,
                        ]
                    } else {
                        constant(2)?.floats()?
                    };
                    ensure!(
                        scales.len() == 4
                            && scales[..2] == [1., 1.]
                            && scales[2] == scales[3]
                            && matches!(scales[2], 2. | 4. | 8.)
                    );
                    for v in &mut y[1..3] {
                        *v = v.checked_mul(scales[2] as usize).context("resize extent")?;
                    }
                }
                op => bail!("unsupported ESP-DL operator {op}"),
            }
            Ok(vec![y])
        })()
        .with_context(|| format!("shape of {} ({})", n.name, n.op))?;
        ensure!(result.len() == n.outs.len(), "{} output count", n.name);
        for (name, d) in n.outs.iter().zip(result) {
            ensure!(d.len() <= 5 && elems(&d)? <= u32::MAX as usize);
            ensure!(
                shapes.insert(name.clone(), d).is_none(),
                "duplicate tensor {name}"
            );
        }
    }
    ensure!(
        !g.outputs.is_empty() && g.outputs.iter().all(|v| shapes.contains_key(v)),
        "undefined graph output"
    );
    Ok(shapes)
}
