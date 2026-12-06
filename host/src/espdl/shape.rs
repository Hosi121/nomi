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
                "Conv" | "DilatedConv" | "MaxPool" | "AveragePool" => {
                    ensure!(
                        x[0] == 1
                            && (x.len() == 4
                                || (matches!(n.op.as_str(), "Conv" | "DilatedConv")
                                    && x.len() == 3))
                    );
                    let (height, width, channels) = if x.len() == 4 {
                        (x[1], x[2], x[3])
                    } else {
                        (1, x[1], x[2])
                    };
                    let (k, s, p) = geometry(n)?;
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
                            .and_then(|v| v.checked_mul(n.ints("dilations").ok()?[1] as usize))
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
                "SpatialPad" => {
                    ensure!(x.len() == 4);
                    let p = n.ints("pads")?;
                    ensure!(p.len() == 4);
                    for i in 0..2 {
                        y[1 + i] = x[1 + i]
                            .checked_add(p[i].try_into()?)
                            .and_then(|v| v.checked_add(usize::try_from(p[i + 2]).ok()?))
                            .context("padded extent")?;
                    }
                }
                "GlobalAveragePool" | "ReduceMean" => {
                    if n.op == "ReduceMean" {
                        let axes = constant(1)?.ints()?;
                        ensure!(
                            (x.len() == 4 && axes == [1, 2]) || (x.len() == 3 && axes == [1]),
                            "spatial ReduceMean required"
                        );
                    }
                    ensure!(matches!(x.len(), 3 | 4) && x[0] == 1);
                    if n.op == "ReduceMean" && n.int("keepdims")? == 0 {
                        y = vec![1, *x.last().unwrap()];
                    } else {
                        y[1..x.len() - 1].fill(1);
                    }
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
                "Sqrt" | "Swish" | "Gelu" | "HardSwish" | "HardSigmoid" | "Sigmoid" | "LUT" => {
                    ensure!(
                        g.constants.contains_key(n.text("lut")?),
                        "undefined INT8 lookup table"
                    );
                }
                "RequantizeLinear" | "QuantizeLinear" | "Softmax" => {}
                "Sub" | "Div" | "Mul" => {
                    if let Ok(t) = constant(1) {
                        ensure!(elems(&t.dims)? == 1);
                    } else {
                        let b = rhs()?;
                        ensure!(
                            b.len() == x.len() && b.iter().zip(x).all(|(r, l)| r == l || *r == 1)
                        );
                        // A contiguous trailing block is repeated for each outer index.
                        let start = b.iter().position(|&v| v != 1).unwrap_or(b.len());
                        ensure!(b[start..] == x[start..], "noncontiguous Mul broadcast");
                    }
                }
                "Add" => {
                    if let Ok(t) = constant(1) {
                        ensure!(
                            matches!(t.dtype, 3 | 5)
                                && x.ends_with(
                                    &t.dims[t.dims.iter().take_while(|&&v| v == 1).count()..]
                                )
                        );
                    } else {
                        ensure!(rhs()? == x);
                    }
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
                    let (starts, ends, axes, steps) = (
                        constant(1)?.ints()?,
                        constant(2)?.ints()?,
                        constant(3)?.ints()?,
                        constant(4)?.ints()?,
                    );
                    ensure!(
                        starts.len() == ends.len()
                            && ends.len() == axes.len()
                            && axes.len() == steps.len()
                    );
                    for j in 0..starts.len() {
                        let a = axis(axes[j], x.len())?;
                        ensure!(
                            steps[j] == 1
                                && starts[j] >= 0
                                && starts[j] < ends[j]
                                && usize::try_from(ends[j])? <= x[a]
                        );
                        y[a] = usize::try_from(ends[j] - starts[j])?;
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
                "Resize" => {
                    ensure!(
                        x.len() == 4
                            && n.text("mode")? == "nearest"
                            && n.text("nearest_mode")? == "floor"
                            && n.text("coordinate_transformation_mode")? == "asymmetric"
                    );
                    let scales = constant(2)?.floats()?;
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
