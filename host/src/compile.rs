use crate::onnx::{self, Graph, Node, Tensor};
use anyhow::{Context, Result, anyhow, bail, ensure};
use nomi::graph::{ConvParams, MAGIC, Op, Span};
use std::collections::{HashMap, HashSet};

fn elements(d: &[u32]) -> Result<u32> {
    d.iter().try_fold(1u32, |n, &v| {
        ensure!(v > 0, "empty axis");
        n.checked_mul(v)
            .context("tensor exceeds 32-bit element count")
    })
}

const PAIR_ROWS: u32 = 16;

#[derive(Copy, Clone)]
pub enum Mode {
    Standard,
    Compact,
    StreamInput,
    StreamBudget(u64),
    Budget(u64),
}

#[derive(Clone)]
struct View {
    owner: String,
    offset: u32,
    len: u32,
}

// Reshapes and outermost contiguous splits can share immutable storage.
// Flatten view chains so every consumer pins the actual allocation.
fn contiguous_views(
    nodes: &[(Node, bool)],
    shapes: &HashMap<String, Vec<u32>>,
    enabled: &HashSet<String>,
) -> Result<HashMap<String, View>> {
    let mut views: HashMap<String, View> = HashMap::new();
    for (node, _) in nodes {
        if node.kind == shuffle::KIND {
            let input = &node.input[0];
            let owner = views.get(input).map_or(input, |v| &v.owner).clone();
            views.insert(
                node.output[0].clone(),
                View {
                    owner,
                    offset: 0,
                    len: elements(&shapes[input])?,
                },
            );
            continue;
        }
        if !matches!(node.kind.as_str(), "Split" | "Reshape" | "Squeeze")
            || !node.output.iter().any(|name| enabled.contains(name))
        {
            continue;
        }
        let input = node.input.first().context("view input")?;
        let Some(shape) = shapes.get(input) else {
            continue;
        };
        if node.kind == "Split" {
            let axis = normalize_axis(
                node.attrs
                    .iter()
                    .find(|a| a.name == "axis")
                    .map_or(0, |a| a.int),
                shape.len(),
            )?;
            if elements(&shape[..axis])? != 1 {
                continue;
            }
        }
        let input_len = elements(shape)?;
        let mut view = views.get(input).cloned().unwrap_or_else(|| View {
            owner: input.clone(),
            offset: 0,
            len: input_len,
        });
        let mut used = 0u32;
        for name in &node.output {
            view.len = elements(shapes.get(name).context("view shape")?)?;
            used = used.checked_add(view.len).context("view length")?;
            if enabled.contains(name) {
                views.insert(name.clone(), view.clone());
            }
            view.offset = view.offset.checked_add(view.len).context("view offset")?;
        }
        ensure!(used == input_len, "view must cover its input");
    }
    Ok(views)
}

#[derive(Clone, Copy)]
struct Tiling {
    rows: u32,
    stream_input: bool,
}
impl Tiling {
    fn resident(rows: u32) -> Self {
        Self {
            rows,
            stream_input: false,
        }
    }
}

struct Donation {
    from: String,
    last_read: usize,
    scratch: Span,
}

struct Layout {
    donations: HashMap<String, Donation>,
    input_scratch: Option<(Span, crate::arena::Lifetime)>,
    lifetimes: HashMap<String, crate::arena::Lifetime>,
    views: HashMap<String, View>,
    spans: HashMap<String, Span>,
    shapes: HashMap<String, Vec<u32>>,
    peak: u32,
}

impl Layout {
    fn build(
        g: &Graph,
        nodes: &[(Node, bool)],
        joins: &HashMap<String, Vec<String>>,
        resizes: &HashMap<String, String>,
        pairs: &HashSet<usize>,
        enabled_views: &HashSet<String>,
        tiling: Tiling,
    ) -> Result<Self> {
        ensure!(
            g.inputs.len() == 1 && !g.outputs.is_empty(),
            "one input and at least one output required"
        );
        let mut shapes = HashMap::new();
        for v in g.inputs.iter().chain(&g.outputs).chain(&g.values) {
            let dims = v.fp32_shape()?;
            elements(&dims)?;
            shapes.insert(v.name.clone(), dims);
        }
        let mut ends = HashMap::new();
        for (step, (n, _)) in nodes.iter().enumerate() {
            let step = step + usize::from(pairs.contains(&step));
            for name in &n.input {
                ends.insert(name.as_str(), step);
                if let Some(parts) = joins.get(name) {
                    for part in parts {
                        ends.insert(resizes.get(part).unwrap_or(part).as_str(), step);
                    }
                }
            }
        }
        for out in &g.outputs {
            ends.insert(out.name.as_str(), nodes.len());
        }
        let views = contiguous_views(nodes, &shapes, enabled_views)?;
        let input = &g.inputs[0].name;
        let names = std::iter::once((input, 0))
            .chain(
                nodes
                    .iter()
                    .enumerate()
                    .flat_map(|(step, (n, _))| n.output.iter().map(move |name| (name, step))),
            )
            .collect::<Vec<_>>();
        // Even unused outputs exist at their defining operation. A chain of
        // virtual tensors pins its physical allocation through its last reader.
        for &(name, first) in &names {
            if let Some(view) = views.get(name) {
                let last = ends.get(name.as_str()).copied().unwrap_or(first);
                let owner_end = ends.entry(view.owner.as_str()).or_default();
                *owner_end = (*owner_end).max(last);
            }
        }
        let mut lifetimes = Vec::with_capacity(names.len() + 1);
        let mut input_scratch = None;
        for &(name, first) in &names {
            let len = elements(shapes.get(name).with_context(|| {
                format!("missing static shape for {name}; run ONNX shape inference")
            })?)?;
            let last = *ends.get(name.as_str()).unwrap_or(&first);
            ensure!(last >= first, "unordered tensor {name}");
            // A fused concat is a logical shape only. Its input spans are read
            // directly by the following pointwise convolution.
            let len = if (name == input && tiling.stream_input)
                || views.contains_key(name)
                || resizes.contains_key(name)
                || joins.contains_key(name)
                || (name != input && pairs.contains(&first))
            {
                0
            } else if name != input
                && first == 0
                && tiling.stream_input
                && nodes[first].0.kind == "NomiVideoReluPool"
            {
                let dims = shapes.get(input).context("video input")?;
                let &[1, c, t, h, w] = dims.as_slice() else {
                    bail!("expected NCTHW video input");
                };
                input_scratch = Some(crate::arena::Lifetime {
                    first,
                    last: first,
                    len: elements(&[c, t.min(3), h, w])?,
                });
                len
            } else if name != input
                && nodes[first].0.kind == channel_tiles::KIND
                && *name != nodes[first].0.output[0]
            {
                let channels = shapes[name][1];
                len / channels * u32::try_from(nodes[first].0.attrs[0].int)?
            } else if name != input && nodes[first].0.kind == "NomiAttention" {
                let keys = *shapes
                    .get(&nodes[first].0.input[1])
                    .and_then(|s| s.last())
                    .context("attention key shape")?;
                len.checked_add(
                    keys.checked_mul(nomi::attention::QUERY_TILE as u32)
                        .context("attention tile")?,
                )
                .context("attention allocation")?
            } else if name != input
                && first
                    .checked_sub(1)
                    .is_some_and(|prev| pairs.contains(&prev))
            {
                let middle = &nodes[first - 1].0.output[0];
                let mid = shapes.get(middle).context("intermediate shape")?;
                ensure!(mid.len() == 4 && shapes[name].len() == 4);
                let consumer = &nodes[first].0;
                let vertical = |consumer: &Node, key: &str, default: u32| -> Result<usize> {
                    consumer.attrs.iter().find(|a| a.name == key).map_or(
                        Ok(default as usize),
                        |a| {
                            usize::try_from(*a.ints.first().context("convolution attribute")?)
                                .context("invalid convolution attribute")
                        },
                    )
                };
                let scratch = nomi::conv::channel_pair_scratch(
                    nomi::Image {
                        channels: mid[1] as usize,
                        height: mid[2] as usize,
                        width: mid[3] as usize,
                    },
                    vertical(consumer, "kernel_shape", 1)?,
                    vertical(consumer, "strides", 1)?,
                    tiling.rows.min(shapes[name][2]) as usize,
                )
                .map_err(|e| anyhow!("{e:?}"))?;
                if tiling.stream_input && first == 1 {
                    let source = &shapes[input];
                    let producer = &nodes[0].0;
                    let image = nomi::Image {
                        channels: source[1] as usize,
                        height: source[2] as usize,
                        width: source[3] as usize,
                    };
                    let per_channel = nomi::conv::channel_pair_scratch(
                        image,
                        vertical(producer, "kernel_shape", 1)?,
                        vertical(producer, "strides", 1)?,
                        scratch / mid[3] as usize,
                    )
                    .map_err(|e| anyhow!("{e:?}"))?;
                    let extra = per_channel
                        .checked_mul(image.channels)
                        .and_then(|n| n.checked_add(scratch))
                        .context("streamed input scratch")?;
                    input_scratch = Some(crate::arena::Lifetime {
                        first,
                        last: first,
                        len: extra.try_into()?,
                    });
                    len
                } else {
                    len.checked_add(scratch.try_into()?)
                        .context("pair scratch size")?
                }
            } else {
                len
            };
            lifetimes.push(crate::arena::Lifetime { first, last, len });
        }
        if let Some(extra) = input_scratch {
            lifetimes.push(extra);
        }
        let (peak, mut assigned) = crate::arena::plan(&lifetimes)?;
        let input_scratch = input_scratch.map(|life| {
            lifetimes.pop();
            (assigned.pop().unwrap(), life)
        });
        let mut spans: HashMap<String, Span> = names
            .iter()
            .copied()
            .map(|(name, _)| name.clone())
            .zip(assigned)
            .collect();
        for &i in pairs {
            let output = &nodes[i + 1].0.output[0];
            spans.get_mut(output).context("paired output")?.len = elements(&shapes[output])?;
        }
        for (n, _) in nodes.iter().filter(|(n, _)| n.kind == "NomiAttention") {
            let name = &n.output[0];
            spans.get_mut(name).context("attention output")?.len = elements(&shapes[name])?;
        }
        for (name, view) in &views {
            let src = spans.get(&view.owner).context("view storage")?;
            ensure!(
                view.offset <= src.len && view.len <= src.len - view.offset,
                "view outside storage"
            );
            spans.insert(
                name.clone(),
                Span {
                    start: src.start + view.offset,
                    len: view.len,
                },
            );
        }
        let lifetimes = names
            .into_iter()
            .map(|(name, _)| name.clone())
            .zip(lifetimes)
            .collect();
        Ok(Self {
            donations: HashMap::new(),
            input_scratch,
            lifetimes,
            views,
            shapes,
            spans,
            peak,
        })
    }
    fn report(&self, nodes: &[(Node, bool)], outputs: &[onnx::Value]) -> Result<serde_json::Value> {
        let mut names: Vec<_> = self.lifetimes.keys().collect();
        names.sort_unstable();
        let mut bindings = Vec::with_capacity(names.len());
        for (id, &name) in names.iter().enumerate() {
            let life = self.lifetimes[name];
            let span = self.spans[name];
            let view = self.views.get(name);
            let owner = match view {
                Some(v) => names
                    .binary_search(&&v.owner)
                    .map_err(|_| anyhow!("missing owner"))?,
                None => id,
            };
            bindings.push(crate::arena::Binding {
                name,
                owner,
                offset: view.map_or(0, |v| v.offset),
                span,
                life,
            });
        }
        if let Some((span, life)) = self.input_scratch {
            bindings.push(crate::arena::Binding {
                name: if life.first == 0 {
                    "video frame history"
                } else {
                    "input row workspace"
                },
                owner: bindings.len(),
                offset: 0,
                span,
                life,
            });
        }
        let mut report = crate::arena::report("f32", self.peak, &bindings);
        if !self.donations.is_empty() {
            let mut writes = Vec::new();
            for (dest, &name) in names.iter().enumerate() {
                if let Some(d) = self.donations.get(name) {
                    let src = names
                        .binary_search(&&d.from)
                        .map_err(|_| anyhow!("missing donor"))?;
                    writes.push(serde_json::json!({
                        "src":src, "dst":dest, "last_read":d.last_read,
                        "start":d.scratch.start, "length":d.scratch.len
                    }));
                }
            }
            report["donations"] = writes.into();
        }
        let mut shuffles = Vec::new();
        for (node, _) in nodes.iter().filter(|(n, _)| n.kind == shuffle::KIND) {
            let id = |s: &String| {
                names
                    .binary_search(&s)
                    .map_err(|_| anyhow!("missing shuffle binding"))
            };
            let source = &node.input[0];
            let last_read = if outputs.iter().any(|o| &o.name == source) {
                nodes.len()
            } else {
                nodes
                    .iter()
                    .rposition(|(n, _)| n.input.contains(source))
                    .context("shuffle source reader")?
            };
            shuffles.push(serde_json::json!({
                "src": id(source)?, "dst": id(&node.output[0])?,
                "scratch": id(&node.output[1])?, "last_read": last_read
            }));
        }
        if !shuffles.is_empty() {
            report["shuffles"] = shuffles.into();
        }
        Ok(report)
    }
}

// Only absorb intermediates with one reader. Shared and exported values keep
// the ordinary ONNX lowering. Validate the exact transpose and softmax axes.
fn attention_node(g: &Graph, nodes: &[Node], uses: &HashMap<&String, usize>) -> Option<Node> {
    let [qt, score, scale, soft, at, value, ..] = nodes else {
        return None;
    };
    let chain = [qt, score, scale, soft, at, value];
    if chain
        .iter()
        .any(|n| !n.domain.is_empty() || n.output.len() != 1)
        || chain.map(|n| n.kind.as_str())
            != [
                "Transpose",
                "MatMul",
                "Mul",
                "Softmax",
                "Transpose",
                "MatMul",
            ]
        || chain[..5]
            .iter()
            .any(|n| uses.get(&n.output[0]) != Some(&1))
        || ![qt, at].iter().all(|n| {
            n.attrs.len() == 1 && n.attrs[0].name == "perm" && n.attrs[0].ints == [0, 1, 3, 2]
        })
        || ![score, scale, value]
            .iter()
            .all(|n| n.attrs.is_empty() && n.input.len() == 2)
        || qt.input.len() != 1
        || score.input[0] != qt.output[0]
        || soft.input != scale.output
        || at.input != soft.output
        || value.input[1] != at.output[0]
        || !(soft.attrs.is_empty()
            || soft.attrs.len() == 1
                && soft.attrs[0].name == "axis"
                && matches!(soft.attrs[0].int, -1 | 3))
    {
        return None;
    }
    let scalar = if scale.input[0] == score.output[0] {
        &scale.input[1]
    } else if scale.input[1] == score.output[0] {
        &scale.input[0]
    } else {
        return None;
    };
    if !g.initializers.iter().any(|t| {
        &t.name == scalar && t.dtype == 1 && t.dims.iter().all(|&x| x == 1) && t.dims.len() <= 4
    }) {
        return None;
    }
    Some(Node {
        name: value.name.clone(),
        kind: "NomiAttention".into(),
        domain: String::new(),
        input: vec![
            qt.input[0].clone(),
            score.input[1].clone(),
            value.input[0].clone(),
            scalar.clone(),
        ],
        output: value.output.clone(),
        attrs: vec![],
    })
}

fn fused_nodes(g: &Graph, mode: Mode) -> Vec<(Node, bool)> {
    let mut uses = HashMap::new();
    for n in &g.nodes {
        for name in &n.input {
            *uses.entry(name).or_insert(0) += 1;
        }
    }
    for o in &g.outputs {
        *uses.entry(&o.name).or_insert(0) += 1;
    }
    let mut nodes = vec![];
    let mut i = 0;
    while i < g.nodes.len() {
        if let Some((node, count)) = video::node(
            &g.nodes[i..],
            &g.initializers,
            &uses,
            !matches!(mode, Mode::Standard),
        ) {
            nodes.push((node, false));
            i += count;
            continue;
        }
        if let Some(n) = attention_node(g, &g.nodes[i..], &uses) {
            nodes.push((n, false));
            i += 6;
            continue;
        }
        let mut n = g.nodes[i].clone();
        let mut fused = false;
        if let [sig, mul, ..] = &g.nodes[i + 1..]
            && n.kind == "Conv"
            && sig.kind == "Sigmoid"
            && mul.kind == "Mul"
            && n.domain.is_empty()
            && sig.domain.is_empty()
            && mul.domain.is_empty()
            && sig.attrs.is_empty()
            && mul.attrs.is_empty()
            && n.output.len() == 1
            && sig.input == n.output
            && sig.output.len() == 1
            && mul.output.len() == 1
            && mul.input.len() == 2
            && mul.input.contains(&sig.output[0])
            && mul.input.contains(&n.output[0])
            && uses.get(&n.output[0]) == Some(&2)
            && uses.get(&sig.output[0]) == Some(&1)
        {
            n.output.clone_from(&mul.output);
            fused = true;
            i += 2;
        }
        nodes.push((n, fused));
        i += 1;
    }
    nodes
}

fn pointwise_joins(g: &Graph, nodes: &[(Node, bool)]) -> HashMap<String, Vec<String>> {
    let mut uses = HashMap::new();
    for (n, _) in nodes {
        for name in &n.input {
            *uses.entry(name.as_str()).or_insert(0) += 1;
        }
    }
    for o in &g.outputs {
        *uses.entry(o.name.as_str()).or_insert(0) += 1;
    }
    let mut joins = HashMap::new();
    for pair in nodes.windows(2) {
        let (a, b) = (&pair[0].0, &pair[1].0);
        let single_use = a.output.len() == 1
            && b.input.first() == a.output.first()
            && uses.get(a.output[0].as_str()) == Some(&1);
        let attr = |n: &Node, k: &str, default: i64| {
            n.attrs
                .iter()
                .find(|a| a.name == k)
                .map_or(default, |a| a.int)
        };
        let vector = |k: &str, want: &[i64], required: bool| {
            b.attrs
                .iter()
                .find(|a| a.name == k)
                .map_or(!required, |a| a.ints == want)
        };
        if single_use
            && a.kind == "Concat"
            && a.input.len() >= 2
            && matches!(attr(a, "axis", 0), 1 | -3)
            && b.kind == "Conv"
            && attr(b, "group", 1) == 1
            && vector("kernel_shape", &[1, 1], true)
            && vector("strides", &[1, 1], false)
            && vector("pads", &[0; 4], false)
        {
            joins.insert(a.output[0].clone(), a.input.clone());
        }
    }
    joins
}

/// A resize can disappear when its only reader is a virtual pointwise concat.
fn joined_resizes(
    g: &Graph,
    nodes: &[(Node, bool)],
    joins: &HashMap<String, Vec<String>>,
) -> HashMap<String, String> {
    let mut uses = HashMap::new();
    for name in nodes
        .iter()
        .flat_map(|(n, _)| &n.input)
        .chain(g.outputs.iter().map(|o| &o.name))
    {
        *uses.entry(name).or_insert(0) += 1;
    }
    let parts: HashSet<_> = joins.values().flatten().collect();
    nodes
        .iter()
        .filter_map(|(n, _)| {
            let output = n.output.first()?;
            let input = n.input.first()?;
            (n.kind == "Resize" && parts.contains(output) && uses.get(output) == Some(&1))
                .then(|| (output.clone(), input.clone()))
        })
        .collect()
}

struct Compiler<'a> {
    layout: Layout,
    joins: HashMap<String, Vec<String>>,
    resizes: HashMap<String, String>,
    constants: HashMap<&'a str, &'a Tensor>,
    stored: HashMap<String, Span>,
    weights: Vec<f32>,
    ops: Vec<Op>,
}

impl Compiler<'_> {
    fn weight(&mut self, name: &str) -> Result<Span> {
        if let Some(s) = self.stored.get(name) {
            return Ok(*s);
        }
        let values = self
            .constants
            .get(name)
            .context("constant weights required")?
            .f32s()?;
        let span = Span {
            start: self.weights.len().try_into()?,
            len: values.len().try_into()?,
        };
        self.weights.extend(values);
        self.stored.insert(name.to_string(), span);
        Ok(span)
    }

    fn lower(&mut self, n: &Node, silu: bool) -> Result<()> {
        ensure!(n.domain.is_empty(), "unsupported domain {}", n.domain);
        let input = |i: usize| n.input.get(i).map(String::as_str).context("missing input");
        let output = |i: usize| {
            n.output
                .get(i)
                .map(String::as_str)
                .context("missing output")
        };
        let span = |name: &str| {
            self.layout
                .spans
                .get(name)
                .copied()
                .with_context(|| format!("missing activation {name}"))
        };
        let shape = |name: &str| {
            self.layout
                .shapes
                .get(name)
                .map(Vec::as_slice)
                .context("missing shape")
        };
        let attr = |key: &str| n.attrs.iter().find(|a| a.name == key);
        let int = |key: &str, default| attr(key).map_or(default, |a| a.int);
        let vec = |key: &str, default: &[i64]| {
            attr(key).map_or_else(|| default.to_vec(), |a| a.ints.clone())
        };
        let x = input(0)?;
        let y = output(0)?;
        let dst = span(y)?;
        let attr_names: &[&str] = match n.kind.as_str() {
            "Conv" => &[
                "kernel_shape",
                "pads",
                "strides",
                "group",
                "dilations",
                "auto_pad",
            ],
            "MaxPool" => &[
                "kernel_shape",
                "pads",
                "strides",
                "dilations",
                "ceil_mode",
                "auto_pad",
                "storage_order",
            ],
            "Split" | "Concat" | "Softmax" => &["axis"],
            "Transpose" => &["perm"],
            "Resize" => &[
                "mode",
                "coordinate_transformation_mode",
                "nearest_mode",
                "cubic_coeff_a",
            ],
            _ => &[],
        };
        for a in &n.attrs {
            ensure!(
                attr_names.contains(&a.name.as_str()),
                "unsupported attribute {}",
                a.name
            );
        }
        if n.kind != "Split" {
            ensure!(n.output.len() == 1);
        }
        match n.kind.as_str() {
            "NomiVideoConv" | "NomiVideoRelu" | "NomiVideoReluPool" => {
                return video::lower(self, n);
            }
            "Conv" if shape(x)?.len() == 5 => return video::planar_conv(self, n, silu),
            "MaxPool" if shape(x)?.len() == 5 => return video::lower(self, n),
            "Relu" => {
                ensure!(n.input.len() == 1 && shape(x)? == shape(y)?);
                self.ops.push(Op::Relu { src: span(x)?, dst });
            }
            "Conv" | "MaxPool" => {
                let s = shape(x)?;
                ensure!(s.len() == 4 && s[0] == 1);
                let chw = s[1..].try_into()?;
                let pads = vec("pads", &[0; 4]);
                let stride = vec("strides", &[1, 1]);
                let kernel = vec("kernel_shape", &[]);
                ensure!(
                    pads.len() == 4
                        && pads[..2] == pads[2..]
                        && kernel.len() == 2
                        && stride.len() == 2
                );
                ensure!(
                    vec("dilations", &[1, 1]) == [1, 1]
                        && attr("auto_pad").is_none_or(|a| a.string == b"NOTSET")
                );
                let pad = [pads[0].try_into()?, pads[1].try_into()?];
                let stride = [stride[0].try_into()?, stride[1].try_into()?];
                let kernel = [kernel[0].try_into()?, kernel[1].try_into()?];
                let src = span(x)?;
                let groups = u32::try_from(int("group", 1))?;
                let out = shape(y)?;
                ensure!(out.len() == 4 && out[0] == 1 && groups > 0);
                let spec = nomi::conv::Conv2d::new(
                    nomi::Image {
                        channels: s[1] as usize,
                        height: s[2] as usize,
                        width: s[3] as usize,
                    },
                    out[1] as usize,
                    kernel.map(|v: u32| v as usize),
                    stride.map(|v: u32| v as usize),
                    pad.map(|v: u32| v as usize),
                    groups as usize,
                )
                .map_err(|e| anyhow!("{e:?}"))?;
                ensure!(
                    spec.output().height == out[2] as usize
                        && spec.output().width == out[3] as usize
                );
                if n.kind == "Conv" {
                    ensure!(
                        n.input.len() == 3
                            && self.constants.get(input(1)?).context("weights")?.dims
                                == [
                                    i64::from(out[1]),
                                    i64::from(s[1] / groups),
                                    i64::from(kernel[0]),
                                    i64::from(kernel[1])
                                ]
                    );
                    ensure!(
                        self.constants.get(input(2)?).context("bias")?.dims == [i64::from(out[1])]
                    );
                    let mut parts = Vec::new();
                    if let Some(inputs) = self.joins.get(x) {
                        let mut first = 0u32;
                        let plane = elements(&s[2..])?;
                        for name in inputs {
                            let p = shape(name)?;
                            ensure!(p.len() == 4 && p[0] == 1 && p[2..] == s[2..]);
                            let original = self.resizes.get(name);
                            let source = original.unwrap_or(name);
                            parts.push((span(source)?, first, plane, original.map(|_| p[3] / 2)));
                            first = first.checked_add(p[1]).context("channel sum")?;
                        }
                        ensure!(first == s[1]);
                    }
                    let weights = self.weight(input(1)?)?;
                    let bias = self.weight(input(2)?)?;
                    if let Some(donation) = self.layout.donations.get(y) {
                        self.ops.push(Op::InPlaceConv {
                            data: dst,
                            scratch: donation.scratch,
                            chw,
                            params: ConvParams {
                                weights,
                                bias,
                                kernel,
                                stride,
                                pad,
                                groups,
                                silu,
                            },
                        });
                        return Ok(());
                    }
                    if !parts.is_empty() {
                        for (src, first_channel, plane, upsample_width) in parts {
                            self.ops.push(if let Some(width) = upsample_width {
                                Op::PointwiseUpsamplePart {
                                    src,
                                    dst,
                                    weights,
                                    bias,
                                    first_channel,
                                    plane,
                                    silu,
                                    width,
                                }
                            } else {
                                Op::PointwisePart {
                                    src,
                                    dst,
                                    weights,
                                    bias,
                                    first_channel,
                                    plane,
                                    silu,
                                }
                            });
                        }
                        return Ok(());
                    }
                    self.ops.push(Op::Conv {
                        src,
                        dst,
                        weights,
                        bias,
                        chw,
                        kernel,
                        stride,
                        pad,
                        groups,
                        silu,
                    });
                } else {
                    ensure!(
                        n.input.len() == 1
                            && out[1] == s[1]
                            && int("ceil_mode", 0) == 0
                            && int("storage_order", 0) == 0
                    );
                    self.ops.push(Op::Pool {
                        src,
                        dst,
                        chw,
                        kernel,
                        stride,
                        pad,
                    });
                }
            }
            "NomiAttention" => {
                let (query, key, value, out) =
                    (shape(x)?, shape(input(1)?)?, shape(input(2)?)?, shape(y)?);
                ensure!(
                    query.len() == 4
                        && key.len() == 4
                        && value.len() == 4
                        && out.len() == 4
                        && query[..3] == key[..3]
                        && query[..2] == value[..2]
                        && value[3] == key[3]
                        && out[..3] == value[..3]
                        && out[3] == query[3],
                    "attention shape"
                );
                let scalar = self
                    .constants
                    .get(input(3)?)
                    .context("attention scalar")?
                    .f32s()?;
                ensure!(scalar.len() == 1);
                self.ops.push(Op::Attention {
                    q: span(x)?,
                    k: span(input(1)?)?,
                    v: span(input(2)?)?,
                    dst,
                    shape: [elements(&query[..2])?, query[2], value[2], query[3], key[3]],
                    scale: scalar[0],
                });
            }
            "Sigmoid" => {
                ensure!(n.input.len() == 1 && shape(x)? == shape(y)?);
                self.ops.push(Op::Sigmoid { src: span(x)?, dst });
            }
            "Add" | "Mul" => {
                ensure!(n.input.len() == 2);
                let b = input(1)?;
                if let Some((val, other)) = [(x, b), (b, x)]
                    .into_iter()
                    .find(|(v, _)| self.constants.contains_key(v))
                {
                    ensure!(n.kind == "Mul" && shape(other)? == shape(y)?);
                    let value = self.constants[val].f32s()?;
                    ensure!(value.len() == 1);
                    self.ops.push(Op::Scale {
                        src: span(other)?,
                        dst,
                        value: value[0],
                    });
                } else {
                    ensure!(
                        shape(x)? == shape(b)? && shape(b)? == shape(y)?,
                        "unsupported broadcast"
                    );
                    let (left, right) = (span(x)?, span(b)?);
                    self.ops.push(if n.kind == "Add" {
                        Op::Add { left, right, dst }
                    } else {
                        Op::Mul { left, right, dst }
                    });
                }
            }
            "Concat" | "Split" => {
                let concat = n.kind == "Concat";
                let (whole, parts) = if concat {
                    (y, &n.input)
                } else {
                    (x, &n.output)
                };
                let d = shape(whole)?;
                let axis = normalize_axis(int("axis", 0), d.len())?;
                let block = elements(&d[axis..])?;
                let mut offset = 0u32;
                let mut sizes = vec![];
                for name in parts {
                    let p = shape(name)?;
                    ensure!(
                        p.len() == d.len()
                            && p[..axis] == d[..axis]
                            && p[axis + 1..] == d[axis + 1..]
                    );
                    sizes.push(i64::from(p[axis]));
                    let count = elements(&p[axis..])?;
                    if !self.joins.contains_key(y)
                        && (concat || !self.layout.views.contains_key(name))
                    {
                        self.ops.push(if concat {
                            Op::CopyBlocks {
                                src: span(name)?,
                                dst,
                                from_block: count,
                                to_block: block,
                                from: 0,
                                to: offset,
                                count,
                            }
                        } else {
                            Op::CopyBlocks {
                                src: span(x)?,
                                dst: span(name)?,
                                from_block: block,
                                to_block: count,
                                from: offset,
                                to: 0,
                                count,
                            }
                        });
                    }
                    offset = offset.checked_add(count).context("span overflow")?;
                }
                ensure!(offset == block);
                if !concat {
                    ensure!((1..=2).contains(&n.input.len()));
                    if let Some(name) = n.input.get(1).filter(|v| !v.is_empty()) {
                        ensure!(
                            sizes
                                == self
                                    .constants
                                    .get(name.as_str())
                                    .context("constant split sizes")?
                                    .i64s()?
                        );
                    } else {
                        ensure!(
                            sizes.windows(2).all(|pair| pair[0] == pair[1]),
                            "unequal implicit split"
                        );
                    }
                }
            }
            "Reshape" | "Squeeze" => {
                let a = span(x)?;
                ensure!(a.len == dst.len);
                let dims = shape(x)?;
                let out = shape(y)?;
                if n.kind == "Squeeze" {
                    ensure!((1..=2).contains(&n.input.len()));
                    let mut kept = dims.to_vec();
                    if let Some(name) = n.input.get(1).filter(|v| !v.is_empty()) {
                        let t = self
                            .constants
                            .get(name.as_str())
                            .context("constant squeeze axes")?;
                        ensure!(t.dims.len() == 1, "expected squeeze axes vector");
                        for v in t.i64s()? {
                            let axis = normalize_axis(v, dims.len())?;
                            ensure!(kept[axis] == 1, "squeeze needs unique singleton axes");
                            kept[axis] = 0;
                        }
                        kept.retain(|&d| d != 0);
                    } else {
                        kept.retain(|&d| d != 1);
                    }
                    ensure!(kept == out, "invalid squeeze shape");
                } else {
                    ensure!(n.input.len() == 2);
                    let requested = self
                        .constants
                        .get(input(1)?)
                        .context("constant reshape shape")?
                        .i64s()?;
                    ensure!(valid_reshape(dims, out, &requested), "invalid reshape");
                }
                if a != dst {
                    self.ops.push(Op::CopyBlocks {
                        src: a,
                        dst,
                        from_block: a.len,
                        to_block: a.len,
                        from: 0,
                        to: 0,
                        count: a.len,
                    });
                }
            }
            "Slice" => {
                let dims = shape(x)?;
                let (axis, start, end) = slice::bounds(n, dims, &self.constants)?;
                let mut expected = dims.to_vec();
                expected[axis] = end - start;
                ensure!(shape(y)? == expected, "slice output shape");
                let inner = elements(&dims[axis + 1..])?;
                let count = (end - start) * inner;
                self.ops.push(Op::CopyBlocks {
                    src: span(x)?,
                    dst,
                    from_block: dims[axis] * inner,
                    to_block: count,
                    from: start * inner,
                    to: 0,
                    count,
                });
            }
            "Transpose" => {
                let a = shape(x)?;
                ensure!(n.input.len() == 1 && a.len() >= 2);
                // Interleave channel groups without adding a runtime opcode.
                // A CopyBlocks instruction moves one group's contiguous planes.
                if a.len() >= 4 && a[0] == 1 {
                    let mut swap: Vec<_> = (0..a.len() as i64).collect();
                    swap.swap(1, 2);
                    if vec("perm", &[]) == swap {
                        ensure!(
                            shape(y)? == swap.iter().map(|&i| a[i as usize]).collect::<Vec<_>>()
                        );
                        let plane = elements(&a[3..])?;
                        let group_size = elements(&a[2..])?;
                        let src = span(x)?;
                        for g in 0..a[1] {
                            self.ops.push(Op::CopyBlocks {
                                src: Span {
                                    start: src
                                        .start
                                        .checked_add(g * group_size)
                                        .context("transpose offset")?,
                                    len: group_size,
                                },
                                dst,
                                from_block: plane,
                                to_block: a[1] * plane,
                                from: 0,
                                to: g * plane,
                                count: plane,
                            });
                        }
                        return Ok(());
                    }
                }
                let mut perm: Vec<_> = (0..a.len() as i64).collect();
                let last = a.len() - 1;
                perm.swap(last, last - 1);
                ensure!(
                    vec("perm", &[]) == perm
                        && shape(y)? == perm.iter().map(|&i| a[i as usize]).collect::<Vec<_>>()
                );
                self.ops.push(Op::TransposeLast {
                    src: span(x)?,
                    dst,
                    rows: a[last - 1],
                    cols: a[last],
                });
            }
            "MatMul" => {
                ensure!(n.input.len() == 2);
                let b = input(1)?;
                let a = shape(x)?;
                let bshape = shape(b)?;
                let o = shape(y)?;
                ensure!(a.len() >= 2 && a.len() == bshape.len() && o.len() == a.len());
                let t = a.len() - 2;
                ensure!(
                    a[..t] == bshape[..t]
                        && a[..t] == o[..t]
                        && a[t + 1] == bshape[t]
                        && o[t..] == [a[t], bshape[t + 1]]
                );
                self.ops.push(Op::MatMul {
                    left: span(x)?,
                    right: span(b)?,
                    dst,
                    m: a[t],
                    k: a[t + 1],
                    n: bshape[t + 1],
                });
            }
            "Softmax" => {
                let a = shape(x)?;
                ensure!(
                    n.input.len() == 1
                        && a == shape(y)?
                        && normalize_axis(int("axis", -1), a.len())? + 1 == a.len()
                );
                self.ops.push(Op::Softmax {
                    src: span(x)?,
                    dst,
                    width: *a.last().context("scalar softmax")?,
                });
            }
            "Resize" => {
                ensure!(n.input.len() == 3 && input(1)?.is_empty());
                for (key, want) in [
                    ("mode", "nearest"),
                    ("coordinate_transformation_mode", "asymmetric"),
                    ("nearest_mode", "floor"),
                ] {
                    ensure!(attr(key).is_some_and(|a| a.string == want.as_bytes()));
                }
                ensure!(
                    self.constants
                        .get(input(2)?)
                        .context("constant scales")?
                        .f32s()?
                        == [1., 1., 2., 2.]
                );
                let s = shape(x)?;
                ensure!(
                    s.len() == 4
                        && s[0] == 1
                        && shape(y)?
                            == [
                                1,
                                s[1],
                                s[2].checked_mul(2).context("height")?,
                                s[3].checked_mul(2).context("width")?
                            ]
                );
                if self.resizes.contains_key(y) {
                    return Ok(());
                }
                self.ops.push(Op::Upsample2x {
                    src: span(x)?,
                    dst,
                    chw: s[1..].try_into()?,
                });
            }
            kind => bail!("unsupported operator {kind}"),
        }
        Ok(())
    }
}

fn valid_reshape(input: &[u32], output: &[u32], requested: &[i64]) -> bool {
    requested.len() == output.len()
        && elements(input).is_ok_and(|n| elements(output).is_ok_and(|m| m == n))
        && requested.iter().filter(|&&n| n == -1).count() <= 1
        && requested
            .iter()
            .zip(output)
            .enumerate()
            .all(|(i, (&n, &size))| match n {
                -1 => true,
                0 => input.get(i) == Some(&size),
                _ => n == i64::from(size),
            })
}

fn normalize_axis(axis: i64, rank: usize) -> Result<usize> {
    let rank = i64::try_from(rank)?;
    let n = if axis < 0 { axis + rank } else { axis };
    ensure!((0..rank).contains(&n), "axis out of range");
    Ok(n as usize)
}

fn compact_layout(
    g: &Graph,
    nodes: &[(Node, bool)],
    joins: &HashMap<String, Vec<String>>,
    resizes: &HashMap<String, String>,
    base: Layout,
    tiling: Tiling,
    budget: Option<u32>,
) -> Result<(Layout, HashSet<usize>)> {
    use std::cmp::Reverse;
    let mut uses = HashMap::new();
    for (n, _) in nodes {
        for s in &n.input {
            *uses.entry(s.as_str()).or_insert(0) += 1;
        }
    }
    for o in &g.outputs {
        *uses.entry(o.name.as_str()).or_insert(0) += 1;
    }
    let mut candidates = Vec::new();
    for (i, pair) in nodes.windows(2).enumerate() {
        let (a, b) = (&pair[0].0, &pair[1].0);
        if a.kind == "Conv"
            && b.kind == "Conv"
            && a.input
                .first()
                .and_then(|v| base.shapes.get(v))
                .is_some_and(|s| s.len() == 4)
            && a.output.len() == 1
            && b.input.first() == a.output.first()
            && uses.get(a.output[0].as_str()) == Some(&1)
            && joins
                .get(&a.input[0])
                .is_none_or(|v| v.len() <= 4 && v.iter().all(|name| !resizes.contains_key(name)))
        {
            let size = base
                .spans
                .get(&a.output[0])
                .context("convolution output")?
                .len;
            candidates.push((Reverse(size), i));
        }
    }
    candidates.sort_unstable();
    let mut pairs = HashSet::new();
    if tiling.stream_input {
        let input = &g.inputs[0].name;
        let video = nodes
            .first()
            .is_some_and(|(n, _)| n.kind == "NomiVideoReluPool");
        ensure!(
            (video || candidates.iter().any(|&(_, i)| i == 0))
                && nodes[0].0.input.first() == Some(input)
                && uses.get(input.as_str()) == Some(&1),
            "streamed input needs a single-consumer convolution pair or fused video stem"
        );
        if !video {
            pairs.insert(0);
        }
    }
    for &(_, i) in &candidates {
        if !pairs.contains(&(i + 1)) && !i.checked_sub(1).is_some_and(|j| pairs.contains(&j)) {
            pairs.insert(i);
        }
    }
    let mut best = Layout::build(g, nodes, joins, resizes, &pairs, &HashSet::new(), tiling)?;
    // Drop fused pairs which do not help the high-water mark. This keeps the
    // ordinary contiguous kernel on the rest of the graph.
    for &(_, i) in candidates.iter().rev() {
        if !(tiling.stream_input && i == 0) && pairs.remove(&i) {
            let trial = Layout::build(g, nodes, joins, resizes, &pairs, &HashSet::new(), tiling)?;
            if trial.peak <= budget.unwrap_or(0).max(best.peak) {
                best = trial;
            } else {
                pairs.insert(i);
            }
        }
    }
    if !tiling.stream_input && best.peak >= base.peak {
        Ok((base, HashSet::new()))
    } else {
        Ok((best, pairs))
    }
}

fn pair_op(operations: &[Op], chw: [u32; 3], rows: u32) -> Result<Op> {
    fn fields(op: &Op) -> Result<(Span, Span, ConvParams)> {
        match *op {
            Op::Conv {
                src,
                dst,
                weights,
                bias,
                kernel,
                stride,
                pad,
                groups,
                silu,
                ..
            } => Ok((
                src,
                dst,
                ConvParams {
                    weights,
                    bias,
                    kernel,
                    stride,
                    pad,
                    groups,
                    silu,
                },
            )),
            Op::PointwisePart {
                src,
                dst,
                weights,
                bias,
                silu,
                ..
            } => Ok((
                src,
                dst,
                ConvParams {
                    weights,
                    bias,
                    kernel: [1, 1],
                    stride: [1, 1],
                    pad: [0, 0],
                    groups: 1,
                    silu,
                },
            )),
            _ => bail!("expected consecutive convolutions"),
        }
    }
    let (last, first_ops) = operations
        .split_last()
        .context("missing convolution pair")?;
    ensure!((1..=4).contains(&first_ops.len()));
    let (_, dst, next) = fields(last)?;
    let (_, _, first) = fields(&first_ops[0])?;
    let mut sources = [Span { start: 0, len: 0 }; 4];
    for (slot, op) in sources.iter_mut().zip(first_ops) {
        *slot = fields(op)?.0;
    }
    Ok(Op::ConvPairRows {
        rows,
        sources,
        dst,
        chw,
        first,
        next,
    })
}

mod channel_tiles;
mod heads;
mod inplace;
mod shuffle;
mod slice;
#[cfg(test)]
mod test_model;
mod video;

struct Plan {
    layout: Layout,
    pairs: HashSet<usize>,
    rows: u32,
    joins: HashMap<String, Vec<String>>,
    resizes: HashMap<String, String>,
}

fn plan(g: &Graph, nodes: &[(Node, bool)], mode: Mode) -> Result<Plan> {
    let joins = pointwise_joins(g, nodes);
    let resizes = joined_resizes(g, nodes, &joins);
    let empty = HashSet::new();
    let base = Layout::build(
        g,
        nodes,
        &joins,
        &resizes,
        &empty,
        &HashSet::new(),
        Tiling::resident(PAIR_ROWS),
    )?;
    let (layout, pairs, tile_rows) = match mode {
        Mode::Standard => (base, empty, PAIR_ROWS),
        Mode::Compact | Mode::StreamInput | Mode::StreamBudget(_) => {
            let (layout, pairs) = compact_layout(
                g,
                nodes,
                &joins,
                &resizes,
                base,
                Tiling {
                    rows: PAIR_ROWS,
                    stream_input: matches!(mode, Mode::StreamInput | Mode::StreamBudget(_)),
                },
                None,
            )?;
            (layout, pairs, PAIR_ROWS)
        }
        Mode::Budget(bytes) => {
            let limit = u32::try_from(bytes / 4).unwrap_or(u32::MAX);
            if base.peak <= limit {
                (base, empty, PAIR_ROWS)
            } else {
                let (mut best, pairs) = compact_layout(
                    g,
                    nodes,
                    &joins,
                    &resizes,
                    base,
                    Tiling::resident(1),
                    Some(limit),
                )?;
                let heights: Vec<_> = pairs
                    .iter()
                    .map(|&i| best.shapes[&nodes[i + 1].0.output[0]][2])
                    .collect();
                let height = heights.iter().copied().max().unwrap_or(1);
                let strips = |rows: u32| {
                    heights
                        .iter()
                        .map(|&h| u64::from(h.div_ceil(rows)))
                        .sum::<u64>()
                };
                let mut best_rows = 1;
                let mut best_cost = (strips(1), best.peak);
                // Only evaluate row counts that reduce the number of strips. For
                // unusually tall inputs, bound host search with geometric samples.
                let mut rows = 1u32;
                while rows < height {
                    rows = if height <= 1024 {
                        heights
                            .iter()
                            .filter_map(|&h| {
                                let n = h.div_ceil(rows);
                                (n > 1).then(|| h.div_ceil(n - 1))
                            })
                            .min()
                            .unwrap_or(height)
                    } else {
                        rows.saturating_mul(2).min(height)
                    };
                    let trial = Layout::build(
                        g,
                        nodes,
                        &joins,
                        &resizes,
                        &pairs,
                        &HashSet::new(),
                        Tiling::resident(rows),
                    )?;
                    let cost = (strips(rows), trial.peak);
                    if trial.peak <= limit && (best.peak > limit || cost < best_cost) {
                        best_cost = cost;
                        best = trial;
                        best_rows = rows;
                    }
                }
                (best, pairs, best_rows)
            }
        }
    };
    let stream_input = matches!(mode, Mode::StreamInput | Mode::StreamBudget(_));
    let tiling = Tiling {
        rows: tile_rows,
        stream_input,
    };
    // A long-lived subview can pin its entire owner. Prefer views when they fit
    // the original schedule's RAM budget. Fall back to the most valuable groups.
    let mut candidates: Vec<_> = nodes
        .iter()
        .filter(|(n, _)| matches!(n.kind.as_str(), "Reshape" | "Squeeze" | "Split"))
        .map(|(n, _)| &n.output)
        .collect();
    candidates.sort_by_key(|group| {
        std::cmp::Reverse(
            group
                .iter()
                .map(|n| u64::from(layout.spans[n].len))
                .sum::<u64>(),
        )
    });
    let all = candidates.iter().flat_map(|g| g.iter().cloned()).collect();
    let trial =
        |set: &HashSet<String>| Layout::build(g, nodes, &joins, &resizes, &pairs, set, tiling);
    let full = trial(&all)?;
    let layout = if full.peak <= layout.peak {
        full
    } else {
        let limit = layout.peak;
        let mut best = layout;
        let mut selected = HashSet::new();
        for group in candidates {
            selected.extend(group.iter().cloned());
            let choice = trial(&selected)?;
            if choice.peak <= limit {
                best = choice;
            } else {
                for n in group {
                    selected.remove(n);
                }
            }
        }
        best
    };
    Ok(Plan {
        layout,
        pairs,
        rows: tile_rows,
        joins,
        resizes,
    })
}

fn fit_budget(
    g: &Graph,
    nodes: &mut Vec<(Node, bool)>,
    chosen: &mut Plan,
    mode: Mode,
) -> Result<()> {
    if let Mode::Budget(bytes) | Mode::StreamBudget(bytes) = mode
        && u64::from(chosen.layout.peak) * 4 > bytes
    {
        if let Some(candidate) = heads::smallest_first(g, nodes, &chosen.layout.shapes)
            && let Ok(alternative) = plan(g, &candidate, mode)
            && alternative.layout.peak < chosen.layout.peak
        {
            *nodes = candidate;
            *chosen = alternative;
        }
        if u64::from(chosen.layout.peak) * 4 > bytes {
            inplace::fit(chosen, g, nodes, bytes)?;
        }
    }
    Ok(())
}

pub fn compile(
    model: onnx::Model,
    mode: Mode,
    report: Option<&std::path::Path>,
) -> Result<Vec<u8>> {
    ensure!(
        model
            .opset
            .iter()
            .any(|o| o.domain.is_empty() && o.version == 13),
        "requires ONNX opset 13"
    );
    let mut g = model.graph.context("missing graph")?;
    ensure!(
        g.nodes.iter().all(|n| !n.kind.starts_with("Nomi")),
        "reserved compiler operation"
    );
    let mut seen: HashSet<_> = g
        .inputs
        .iter()
        .map(|v| v.name.as_str())
        .chain(g.initializers.iter().map(|t| t.name.as_str()))
        .collect();
    for n in &g.nodes {
        for i in &n.input {
            ensure!(
                i.is_empty() || seen.contains(i.as_str()),
                "{} has unordered or missing input {i}",
                n.name
            );
        }
        for o in &n.output {
            ensure!(seen.insert(o), "duplicate tensor {o}");
        }
    }
    slice::normalize(&mut g)?;
    let mut nodes = fused_nodes(&g, mode);
    let constants = g
        .initializers
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect::<HashMap<_, _>>();
    let mut chosen = plan(&g, &nodes, mode)?;
    fit_budget(&g, &mut nodes, &mut chosen, mode)?;
    let mut branches = HashMap::new();
    if (matches!(mode, Mode::Compact | Mode::StreamInput)
        || matches!(mode, Mode::Budget(bytes) | Mode::StreamBudget(bytes) if u64::from(chosen.layout.peak) * 4 > bytes))
        && let Some((mut candidate, blocks)) = shuffle::candidate(&g, &nodes, &chosen.layout)
    {
        let mut alternative = plan(&g, &candidate, mode)?;
        fit_budget(&g, &mut candidate, &mut alternative, mode)?;
        if alternative.layout.peak < chosen.layout.peak {
            nodes = candidate;
            chosen = alternative;
            branches = blocks;
        }
    }
    let tiles = channel_tiles::select(&g, &mut nodes, &mut chosen, mode)?;
    let Plan {
        layout,
        pairs,
        rows: tile_rows,
        joins,
        resizes,
    } = chosen;
    let stream_input = matches!(mode, Mode::StreamInput | Mode::StreamBudget(_));
    if let Mode::Budget(bytes) | Mode::StreamBudget(bytes) = mode {
        ensure!(
            u64::from(layout.peak) * 4 <= bytes,
            "no candidate fits {bytes} bytes; selected plan needs {} bytes",
            u64::from(layout.peak) * 4
        );
    }
    let mut c = Compiler {
        layout,
        joins,
        resizes,
        constants,
        stored: HashMap::new(),
        weights: vec![],
        ops: vec![],
    };
    let mut first_op = 0;
    for (i, (n, fused)) in nodes.iter().enumerate() {
        if pairs.contains(&i) {
            first_op = c.ops.len();
        }
        if n.kind == shuffle::KIND {
            branches[&n.output[0]].lower(&mut c, n)
        } else if n.kind == channel_tiles::KIND {
            tiles[&n.output[0]].lower(&mut c, n)
        } else {
            c.lower(n, *fused)
        }
        .with_context(|| format!("{} ({})", n.name, n.kind))?;
        if i.checked_sub(1).is_some_and(|prev| pairs.contains(&prev)) {
            let input = &nodes[i - 1].0.input[0];
            let shape = &c.layout.shapes[input];
            let op = pair_op(&c.ops[first_op..], shape[1..].try_into()?, tile_rows)?;
            c.ops.truncate(first_op);
            if stream_input && i == 1 {
                let Op::ConvPairRows {
                    dst,
                    chw,
                    first,
                    next,
                    rows,
                    ..
                } = op
                else {
                    unreachable!()
                };
                c.ops.push(Op::InputConvPairRows {
                    scratch: c.layout.input_scratch.context("input workspace")?.0,
                    dst,
                    chw,
                    first,
                    next,
                    rows,
                });
            } else {
                c.ops.push(op);
            }
        }
    }
    let input = c.layout.spans[&g.inputs[0].name];
    let mut plan = vec![];
    for op in &c.ops {
        plan.extend(postcard::to_allocvec(op)?);
    }
    let mut bytes = MAGIC.to_vec();
    for v in [
        c.layout.peak,
        input.start,
        input.len,
        g.outputs.len().try_into()?,
        plan.len().try_into()?,
        c.weights.len().try_into()?,
    ] {
        bytes.extend(v.to_le_bytes());
    }
    for o in &g.outputs {
        let s = c.layout.spans.get(&o.name).context("missing output")?;
        bytes.extend(s.start.to_le_bytes());
        bytes.extend(s.len.to_le_bytes());
    }
    bytes.extend(&plan);
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    for v in &c.weights {
        bytes.extend(v.to_le_bytes());
    }
    eprintln!(
        "{} graph nodes, {} execution operations, {} bytes plan, {} bytes weights, {} bytes FP32 arena",
        g.nodes.len(),
        c.ops.len(),
        plan.len(),
        c.weights.len() * 4,
        u64::from(c.layout.peak) * 4
    );
    if let Some(path) = report {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&c.layout.report(&nodes, &g.outputs)?)?,
        )?;
    }
    Ok(bytes)
}
