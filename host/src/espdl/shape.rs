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
            && n.ints("dilations")? == [1, 1]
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
        input.dtype == 3
            && (1..=5).contains(&input.dims.len())
            && elems(&input.dims)? <= u32::MAX as usize
    );
    let mut shapes = HashMap::from([(g.input.clone(), input.dims.clone())]);
    for n in &g.nodes {
        let result = (|| -> Result<Vec<Vec<usize>>> {
            ensure!(n.text("quant_type")? == "S8");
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
                "Conv" | "MaxPool" => {
                    ensure!(x.len() == 4 && x[0] == 1);
                    let (k, s, p) = geometry(n)?;
                    let (oc, groups) = if n.op == "Conv" {
                        constant(1)?;
                        (
                            elems(&constant(2)?.dims)?,
                            usize::try_from(n.int("group")?)?,
                        )
                    } else {
                        (x[3], x[3])
                    };
                    let c = nomi::conv::Conv2d::new(
                        nomi::Image {
                            channels: x[3],
                            height: x[1],
                            width: x[2],
                        },
                        oc,
                        k,
                        s,
                        p,
                        groups,
                    )
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                    y = vec![1, c.output().height, c.output().width, oc];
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
                        input.dtype == 3 && output.dtype == 3 && input.exp == output.exp,
                        "InsertZeros requires equal INT8 scales"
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
                "Swish" => {
                    ensure!(
                        g.constants.contains_key(n.text("lut")?),
                        "undefined Swish table"
                    );
                }
                "RequantizeLinear" | "QuantizeLinear" | "Softmax" => {}
                "Mul" => ensure!(constant(1)?.raw.len() == 1),
                "Add" => ensure!(rhs()? == x),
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
                            && constant(2)?.floats()? == [1., 1., 2., 2.]
                            && n.text("mode")? == "nearest"
                            && n.text("nearest_mode")? == "floor"
                            && n.text("coordinate_transformation_mode")? == "asymmetric"
                    );
                    y[1] = y[1].checked_mul(2).context("height")?;
                    y[2] = y[2].checked_mul(2).context("width")?;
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
