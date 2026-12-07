//! A pointwise producer and a depthwise consumer have independent output
//! channels. Keep just a tile of the full-resolution activations in the arena.
use super::*;

pub(super) const KIND: &str = "NomiDepthwiseTiles";

pub(super) struct Chain {
    pointwise: (Node, bool),
    depthwise: (Node, bool),
}

fn group(n: &Node) -> i64 {
    n.attrs
        .iter()
        .find(|a| a.name == "group")
        .map_or(1, |a| a.int)
}

fn matches(g: &Graph, nodes: &[(Node, bool)], layout: &Layout, mode: Mode) -> Vec<usize> {
    if !nodes
        .windows(3)
        .any(|w| w[0].0.kind == "Conv" && w[1].0.kind == "Relu" && w[2].0.kind == "Conv")
    {
        return Vec::new();
    }
    let mut uses = HashMap::new();
    for s in nodes
        .iter()
        .flat_map(|(n, _)| &n.input)
        .chain(g.outputs.iter().map(|o| &o.name))
    {
        *uses.entry(s.as_str()).or_insert(0) += 1;
    }
    let constants: HashMap<_, _> = g
        .initializers
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    // Optimize where live storage peaks. Operators outside those steps can
    // keep the unbroken channel range for the worker and avoid extra dispatch.
    let mut delta = vec![0i64; nodes.len() + 2];
    for l in layout
        .lifetimes
        .values()
        .chain(layout.input_scratch.iter().map(|(_, l)| l))
    {
        delta[l.first] += i64::from(l.len);
        delta[l.last + 1] -= i64::from(l.len);
    }
    let mut live = 0;
    let pressure: Vec<_> = delta[..nodes.len()]
        .iter()
        .map(|&n| {
            live += n;
            live as u64 * 4
        })
        .collect();
    let peak = pressure.iter().copied().max().unwrap_or(0);
    let threshold = match mode {
        Mode::Budget(limit) | Mode::StreamBudget(limit) => peak.min(limit.saturating_add(1)),
        _ => peak,
    };
    let mut chosen = Vec::new();
    for (i, window) in nodes.windows(3).enumerate() {
        let [(p, _), (r, _), (d, _)] = window else {
            unreachable!()
        };
        if !pressure[i..i + 3].iter().any(|&v| v >= threshold)
            || chosen.last().is_some_and(|j| i < j + 3)
            || p.kind != "Conv"
            || r.kind != "Relu"
            || d.kind != "Conv"
            || !r.domain.is_empty()
            || !r.attrs.is_empty()
            || p.output.len() != 1
            || r.output.len() != 1
            || d.output.len() != 1
            || r.input != p.output
            || d.input.first() != r.output.first()
            || uses.get(p.output[0].as_str()) != Some(&1)
            || uses.get(r.output[0].as_str()) != Some(&1)
        {
            continue;
        }
        let Some(w) = p.input.get(1).and_then(|s| constants.get(s.as_str())) else {
            continue;
        };
        let mid = &layout.shapes[&p.output[0]];
        if !matches!(mid.len(), 4 | 5)
            || w.dims.len() != mid.len()
            || !w.dims[2..].iter().all(|&k| k == 1)
            || group(p) != 1
            || group(d) != i64::from(mid[1])
            || mid[1] < 2
            || layout.shapes[&r.output[0]] != *mid
            || layout.shapes[&d.output[0]].get(1) != Some(&mid[1])
            || p.attrs.iter().any(|a| match a.name.as_str() {
                "pads" => a.ints.iter().any(|&p| p != 0),
                "strides" => a.ints.iter().any(|&s| s != 1),
                _ => false,
            })
        {
            continue;
        }
        chosen.push(i);
    }
    chosen
}

pub(super) fn select(
    g: &Graph,
    nodes: &mut Vec<(Node, bool)>,
    chosen: &mut Plan,
    mode: Mode,
) -> Result<HashMap<String, Chain>> {
    let budget = match mode {
        Mode::Compact | Mode::StreamInput => None,
        Mode::Budget(n) | Mode::StreamBudget(n) if u64::from(chosen.layout.peak) * 4 > n => Some(n),
        _ => return Ok(HashMap::new()),
    };
    let starts = matches(g, nodes, &chosen.layout, mode);
    if starts.is_empty() {
        return Ok(HashMap::new());
    }
    let mut trial = Vec::new();
    let mut chains = HashMap::new();
    let mut prev = 0;
    for i in starts {
        trial.extend_from_slice(&nodes[prev..i]);
        let (p, r, d) = (&nodes[i], &nodes[i + 1].0, &nodes[i + 2]);
        chains.insert(
            d.0.output[0].clone(),
            Chain {
                pointwise: p.clone(),
                depthwise: d.clone(),
            },
        );
        trial.push((
            Node {
                kind: KIND.into(),
                name: p.0.name.clone(),
                input: vec![p.0.input[0].clone()],
                output: vec![
                    d.0.output[0].clone(),
                    p.0.output[0].clone(),
                    r.output[0].clone(),
                ],
                attrs: vec![onnx::Attr {
                    name: "channels_per_tile".into(),
                    ..Default::default()
                }],
                ..Default::default()
            },
            false,
        ));
        prev = i + 3;
    }
    trial.extend_from_slice(&nodes[prev..]);
    let mut accepted = None;
    // Prefer larger tiles that meet an explicit budget. Compact mode uses a
    // fixed upper bound on scratch per full-resolution spatial position.
    for width in [32, 16, 8, 4, 2, 1] {
        for (n, _) in trial.iter_mut().filter(|(n, _)| n.kind == KIND) {
            let channels = chosen.layout.shapes[&n.output[1]][1];
            n.attrs[0].int = i64::from(width.min(channels.div_ceil(2)));
        }
        let mut candidate = trial.clone();
        let Ok(mut plan) = plan(g, &candidate, mode) else {
            continue;
        };
        fit_budget(g, &mut candidate, &mut plan, mode)?;
        if plan.layout.peak < chosen.layout.peak {
            *chosen = plan;
            accepted = Some(candidate);
        }
        if budget.is_none_or(|n| u64::from(chosen.layout.peak) * 4 <= n) {
            break;
        }
    }
    if let Some(replacement) = accepted {
        *nodes = replacement;
        Ok(chains)
    } else {
        Ok(HashMap::new())
    }
}

fn channel_range(s: Span, channels: u32, first: u32, count: u32) -> Result<Span> {
    ensure!(
        channels > 0
            && s.len.is_multiple_of(channels)
            && count <= channels
            && first <= channels - count
    );
    let stride = s.len / channels;
    Ok(Span {
        start: s
            .start
            .checked_add(first * stride)
            .context("channel offset")?,
        len: count * stride,
    })
}

fn tile(op: &Op, src: Span, dst: Span, first: u32, count: u32, depthwise: bool) -> Result<Op> {
    if let Op::VideoDepthwise {
        mut cthw,
        weights,
        bias,
        stride,
        silu,
        ..
    } = *op
    {
        ensure!(depthwise && cthw[0] == bias.len);
        let channels = cthw[0];
        cthw[0] = count;
        return Ok(Op::VideoDepthwise {
            src,
            dst,
            cthw,
            weights: channel_range(weights, channels, first, count)?,
            bias: channel_range(bias, channels, first, count)?,
            stride,
            silu,
        });
    }
    let Op::Conv {
        weights,
        bias,
        mut chw,
        kernel,
        stride,
        pad,
        mut groups,
        silu,
        ..
    } = *op
    else {
        bail!("expected a planar convolution")
    };
    let channels = bias.len;
    if depthwise {
        ensure!(groups == channels && chw[0].is_multiple_of(channels));
        chw[0] = chw[0] / channels * count;
        groups = count;
    } else {
        ensure!(groups == 1 && kernel == [1, 1] && stride == [1, 1] && pad == [0, 0]);
    }
    Ok(Op::Conv {
        src,
        dst,
        weights: channel_range(weights, channels, first, count)?,
        bias: channel_range(bias, channels, first, count)?,
        chw,
        kernel,
        stride,
        pad,
        groups,
        silu,
    })
}

impl Chain {
    pub(super) fn lower(&self, c: &mut Compiler<'_>, n: &Node) -> Result<()> {
        let mut lower_conv = |(conv, silu): &(Node, bool)| -> Result<Op> {
            let before = c.ops.len();
            c.lower(conv, *silu)?;
            ensure!(c.ops.len() == before + 1, "expected one planar convolution");
            c.ops.pop().context("missing convolution")
        };
        let producer = lower_conv(&self.pointwise)?;
        let consumer = lower_conv(&self.depthwise)?;
        let input = c.layout.spans[&n.input[0]];
        let output = c.layout.spans[&n.output[0]];
        let buf = c.layout.spans[&n.output[1]];
        let activated = c.layout.spans[&n.output[2]];
        let channels = c.layout.shapes[&n.output[1]][1];
        let width = u32::try_from(n.attrs[0].int)?;
        ensure!(width > 0 && buf.len == activated.len && buf.len.is_multiple_of(width));
        let plane = buf.len / width;
        for first in (0..channels).step_by(width as usize) {
            let count = width.min(channels - first);
            let pre = Span {
                start: buf.start,
                len: plane * count,
            };
            let post = Span {
                start: activated.start,
                len: pre.len,
            };
            c.ops
                .push(tile(&producer, input, pre, first, count, false)?);
            c.ops.push(Op::Relu {
                src: pre,
                dst: post,
            });
            c.ops.push(tile(
                &consumer,
                post,
                channel_range(output, channels, first, count)?,
                first,
                count,
                true,
            )?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
