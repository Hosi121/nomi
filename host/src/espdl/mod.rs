//! Compile plaintext S3/P4 symmetric INT8 ESP-DL graphs to nomi execution plans.
mod bands;
mod channels;
mod detector;
mod dilation;
mod energy;
mod exp;
mod frames;
mod insert_zeros;
mod normalize;
mod output_split;
mod reader;
mod reduce;
mod shape;
mod shuffle;
#[cfg(test)]
mod spatial_tests;
mod temporal;
#[cfg(test)]
mod temporal_tests;
mod tensor;
#[cfg(test)]
mod test_graph;
mod tiles;
mod transformer;
mod views;
mod wide;
use crate::arena::{self, Lifetime};
use anyhow::{Context, Result, anyhow, bail, ensure};
use nomi::{
    graph::Span,
    qgraph::{MAGIC, Op},
    quant::{Requant, Rounding},
};
use reader::{Graph, Node};
use shape::{axis, elems, geometry, strides};
use std::collections::{HashMap, HashSet};

struct Step<'a> {
    n: &'a Node,
    fused: Option<&'a Node>,
}
impl Step<'_> {
    fn outputs(&self) -> &[String] {
        &self.fused.unwrap_or(self.n).outs
    }
}

fn steps<'a>(g: &'a Graph<'_>) -> Vec<Step<'a>> {
    // A private producer output can be consumed directly, even when another
    // branch is scheduled between producer and activation. Graph outputs are
    // observable too and therefore count as consumers.
    let mut sole_consumer = HashMap::new();
    for (i, n) in g.nodes.iter().enumerate() {
        for v in &n.ins {
            sole_consumer
                .entry(v.as_str())
                .and_modify(|c| *c = None)
                .or_insert(Some(i));
        }
    }
    for v in &g.outputs {
        sole_consumer.insert(v.as_str(), None);
    }
    let mut folded = vec![false; g.nodes.len()];
    let mut steps = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        if folded[i] {
            continue;
        }
        let fused = match n.outs.as_slice() {
            [v] => sole_consumer
                .get(v.as_str())
                .copied()
                .flatten()
                .filter(|&j| {
                    let f = &g.nodes[j];
                    j > i
                        && f.ins.first() == Some(v)
                        && (j == i + 1 || f.ins[1..].iter().all(|s| g.constants.contains_key(s)))
                        && !(n.op == "Softmax"
                            && g.vals.get(&n.ins[0]).is_some_and(|x| x.dtype == 5))
                        && (matches!(
                            (n.op.as_str(), f.op.as_str()),
                            ("Conv" | "SubpixelConv2x", "Swish" | "SigmoidProduct")
                                | ("LaneConv", "LeakyRelu")
                                | ("Softmax", "QuantizeLinear")
                        ) || (n.op == "Add"
                            && n.ins.len() == 2
                            && g.constants.get(&n.ins[1]).is_some_and(|t| {
                                t.dtype == 3 && t.raw.len() == 1 && t.dims.iter().all(|&d| d == 1)
                            })
                            && [&n.ins[0], v, &f.outs[0]]
                                .iter()
                                .all(|&name| g.vals.get(name).is_some_and(|v| v.dtype == 3))
                            && matches!(
                                f.op.as_str(),
                                "Sigmoid"
                                    | "Swish"
                                    | "LeakyRelu"
                                    | "HardSigmoid"
                                    | "HardSwish"
                                    | "Gelu"
                                    | "LUT"
                                    | "SigmoidProduct"
                            )))
                }),
            _ => None,
        };
        if let Some(j) = fused {
            folded[j] = true;
        }
        steps.push(Step {
            n,
            fused: fused.map(|j| &g.nodes[j]),
        });
    }
    steps
}

struct Joined {
    parts: Vec<String>,
    upsample: u8,
}

fn joined_inputs(
    g: &Graph<'_>,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<(HashMap<String, Joined>, HashSet<String>)> {
    let mut producers = HashMap::new();
    let mut uses = HashMap::new();
    for n in &g.nodes {
        for v in &n.outs {
            producers.insert(v, n);
        }
        for v in &n.ins {
            *uses.entry(v).or_insert(0) += 1;
        }
    }
    for v in &g.outputs {
        *uses.entry(v).or_insert(0) += 1;
    }
    let mut joined = HashMap::new();
    let mut skip = HashSet::new();
    let mut projections = HashMap::new();
    for conv in g
        .nodes
        .iter()
        .filter(|n| n.op == "Conv" && n.text("quant_type").ok() == Some("S8"))
    {
        let x = &conv.ins[0];
        let Some(cat) = producers.get(x) else {
            continue;
        };
        if cat.op != "Concat"
            || !(2..=4).contains(&cat.ins.len())
            || shapes[x].len() != 4
            || axis(cat.int("axis")?, 4)? != 3
            || conv.int("group")? != 1
            || geometry(conv)? != ([1, 1], [1, 1], [0, 0])
        {
            continue;
        }
        *projections.entry(x).or_insert(0) += 1;
    }
    for (x, count) in projections {
        // Shared concatenations can be elided only if every reader can
        // consume the original inputs. Exported tensors count as readers.
        if uses[x] != count {
            continue;
        }
        let cat = producers[x];
        let mut parts = vec![];
        let mut upsample = 0;
        for (i, name) in cat.ins.iter().enumerate() {
            // Split and resize are exact only at an unchanged activation scale.
            let exp = |v: &String| g.vals.get(v).map(|t| t.exp);
            ensure!(
                exp(x).is_some() && exp(x) == exp(name),
                "concat changes activation scale"
            );
            if let Some(resize) = producers.get(name).filter(|p| {
                p.op == "Resize"
                    && p.text("mode").ok() == Some("nearest")
                    && uses[name] == 1
                    && shapes[&p.ins[0]][1].checked_mul(2) == Some(shapes[name][1])
            }) {
                let src = &resize.ins[0];
                ensure!(exp(src) == exp(name), "resize changes activation scale");
                upsample |= 1 << i;
                skip.insert(name.clone());
                parts.push(src.clone());
            } else {
                parts.push(name.clone());
            }
        }
        if count != 1 && upsample == 0 {
            continue;
        }
        skip.insert(x.clone());
        joined.insert(x.clone(), Joined { parts, upsample });
    }
    Ok((joined, skip))
}

struct Compiler<'a> {
    g: Graph<'a>,
    shapes: HashMap<String, Vec<usize>>,
    spans: HashMap<String, Span>,
    weights: Vec<u8>,
    shifts: HashMap<Vec<u8>, Span>,
    tables: HashMap<[u8; 256], Span>,
    table_group: u32,
    attention_exp: Option<Span>,
    blocked_values: HashSet<String>,
    blocked_keys: HashSet<String>,
    sigmoid_tables: HashMap<i32, Span>,
    rounding: Rounding,
    joined: HashMap<String, Joined>,
}
impl Compiler<'_> {
    fn store(&mut self, data: &[u8], align: usize) -> Result<Span> {
        self.weights.resize(
            self.weights
                .len()
                .checked_next_multiple_of(align)
                .context("bank size")?,
            0,
        );
        let s = Span {
            start: self.weights.len().try_into()?,
            len: data.len().try_into()?,
        };
        self.weights.extend_from_slice(data);
        Ok(s)
    }
    fn store_table(&mut self, bytes: &[u8]) -> Result<Span> {
        let table: &[u8; 256] = bytes.try_into().context("INT8 lookup table length")?;
        if table
            .iter()
            .enumerate()
            .all(|(i, &v)| v == i.saturating_sub(128) as u8)
        {
            return Ok(nomi::qgraph::Lookup::RELU);
        }
        if let Some(&span) = self.tables.get(table) {
            return Ok(span);
        }
        let span = {
            // Both chips gather aligned words by unsigned byte index. Four
            // distinct tables share a bank. Only the last bank may have gaps.
            let column = self.tables.len() % 4;
            if column == 0 {
                self.table_group = self.store(&[0; 1024], 16)?.start;
            }
            let start = self.table_group as usize + column;
            for i in 0..256 {
                self.weights[start + 4 * i] = table[i ^ 128];
            }
            Span {
                start: start.try_into()?,
                len: 1021,
            }
        };
        self.tables.insert(*table, span);
        Ok(span)
    }
    fn activation_table(&mut self, n: &Node, relu: bool) -> Result<Span> {
        let bytes = self.activation_codes(n, relu)?;
        self.store_table(&bytes)
    }
    fn activation_codes(&self, n: &Node, relu: bool) -> Result<[u8; 256]> {
        let t = self
            .g
            .constants
            .get(n.text("lut")?)
            .context("missing activation table")?;
        ensure!(t.dtype == 3);
        let mut bytes: [u8; 256] = t.raw.try_into().context("expected 256 activation codes")?;
        if n.op == "SigmoidProduct" {
            let q = Requant::new(n.int("shift")?.try_into()?, self.rounding)
                .map_err(|e| anyhow!("{e:?}"))?;
            for (i, v) in bytes.iter_mut().enumerate() {
                *v = q.apply((i as i32 - 128) * i32::from(*v as i8)) as u8;
            }
        }
        if relu {
            let zero = bytes[128];
            bytes[..128].fill(zero);
        }
        Ok(bytes)
    }

    fn exp(&self, name: &str) -> Result<i32> {
        if let Some(v) = self.g.vals.get(name) {
            return Ok(v.exp);
        }
        match self.g.constants.get(name).map(|v| v.exp.as_slice()) {
            Some([e]) => Ok(*e),
            _ => bail!("missing exponent for {name}"),
        }
    }
    fn add_copy(
        &self,
        ops: &mut Vec<Op>,
        names: (&str, &str),
        dims: &[usize],
        read: &[usize],
        write: &[usize],
        offset: (usize, usize),
    ) -> Result<()> {
        ensure!(dims.len() <= 5 && read.len() == dims.len() && write.len() == dims.len());
        let array = |v: &[usize], fill: u32| -> Result<[u32; 5]> {
            let mut a = [fill; 5];
            for (o, &n) in a[5 - v.len()..].iter_mut().zip(v) {
                *o = n.try_into()?;
            }
            Ok(a)
        };
        let wide = self.g.vals[names.0].dtype == 5;
        ensure!(self.g.vals[names.0].dtype == self.g.vals[names.1].dtype);
        let width = if wide { 2 } else { 1 };
        let bytes = |v: usize| v.checked_mul(width).context("byte stride");
        let mut dims = array(dims, 1)?;
        let mut read = array(
            &read.iter().map(|&v| bytes(v)).collect::<Result<Vec<_>>>()?,
            0,
        )?;
        let mut write = array(
            &write
                .iter()
                .map(|&v| bytes(v))
                .collect::<Result<Vec<_>>>()?,
            0,
        )?;
        let mut copies = width;
        if wide && read[4] == 2 && write[4] == 2 {
            read[4] = 1;
            write[4] = 1;
            dims[4] = dims[4].checked_mul(2).context("byte extent")?;
            copies = 1;
        }
        for lane in 0..copies {
            ops.push(Op::Copy {
                src: self.spans[names.0],
                dst: self.spans[names.1],
                dims,
                read,
                write,
                from: (bytes(offset.0)? + lane).try_into()?,
                to: (bytes(offset.1)? + lane).try_into()?,
            });
        }
        Ok(())
    }

    fn lower(&mut self, n: &Node, fused: Option<&Node>) -> Result<Vec<Op>> {
        if n.op == "Add"
            && let Some(f) = fused
        {
            // ESP-DL saturates the integer sum before indexing the LUT,
            // including when the intermediate carries a new exponent.
            let (x, b) = (&n.ins[0], &n.ins[1]);
            ensure!(self.exp(x)? == self.exp(b)?, "mixed Add input scales");
            let bias = self.g.constants[b].raw[0] as i8;
            let codes = self.activation_codes(f, false)?;
            let adjusted: [u8; 256] = std::array::from_fn(|i| {
                let input = (i as i16 - 128) as i8;
                codes[(input.saturating_add(bias) as u8 ^ 128) as usize]
            });
            return Ok(vec![Op::Lut {
                src: self.spans[x],
                dst: self.spans[&f.outs[0]],
                table: self.store_table(&adjusted)?,
            }]);
        }
        if let Some(op) = self.detector_op(n)? {
            ensure!(fused.is_none());
            return Ok(vec![op]);
        }
        if let Some(op) = self.tensor_op(n)? {
            ensure!(fused.is_none());
            return Ok(vec![op]);
        }
        if let Some(op) = self.transformer_op(n)? {
            ensure!(fused.is_none());
            return Ok(vec![op]);
        }
        if let Some(op) = self.wide_op(n)? {
            ensure!(fused.is_none());
            return Ok(vec![op]);
        }
        let x = n.ins.first().context("input")?;
        let y = fused.unwrap_or(n).outs.first().context("output")?;
        let src = if self.joined.contains_key(x) {
            Span { start: 0, len: 0 }
        } else {
            self.spans[x]
        };
        let dst = self.spans[y];
        let shape = self.shapes[x].clone();
        let mut ops = vec![];
        let conv_hw = || -> Result<[u32; 3]> {
            ensure!(shape.len() == 4 && shape[0] == 1);
            Ok([
                shape[1].try_into()?,
                shape[2].try_into()?,
                shape[3].try_into()?,
            ])
        };
        let scale = |shift: i32, mode| -> Result<Requant> {
            Requant::new(shift.try_into()?, mode).map_err(|e| anyhow!("{e:?}"))
        };
        let table = |f: &dyn Fn(i8) -> i8| -> Vec<u8> {
            (-128i16..=127).map(|v| f(v as i8) as u8).collect()
        };
        if matches!(
            n.op.as_str(),
            "Reshape" | "Squeeze" | "Unsqueeze" | "Flatten" | "Transpose" | "Slice"
        ) {
            ensure!(
                self.exp(x)? == self.exp(y)?,
                "layout operation changes scale"
            );
        }
        match n.op.as_str() {
            "ChannelCopy" => self.copy_channels(n, &mut ops)?,
            "Interleave" => ops.push(self.interleave(n)?),
            "GatherPhases" | "ScatterPhases" => self.phases(n, &mut ops)?,
            "Conv" | "LaneConv" | "Gemm" | "SubpixelConv2x" => {
                let subpixel = n.op == "SubpixelConv2x";
                ensure!(matches!(n.ins.len(), 2 | 3));
                let relu = match n.text("activation")? {
                    "Relu" => true,
                    "Linear" => false,
                    name => bail!("unsupported convolution activation {name}"),
                };
                let gemm = n.op == "Gemm";
                let (kernel, stride, pad) = if gemm {
                    ([1, 1], [1, 1], [0, 0])
                } else {
                    geometry(n)?
                };
                let [kh, kw] = kernel;
                let ic = *shape.last().context("missing channels")?;
                let hwc = if shape.len() == 3 && !gemm {
                    [1, shape[1].try_into()?, ic.try_into()?]
                } else if gemm {
                    [1, (elems(&shape)? / ic).try_into()?, ic.try_into()?]
                } else {
                    conv_hw()?
                };
                let groups = if gemm {
                    1
                } else {
                    usize::try_from(n.int("group")?)?
                };
                let out = *self.shapes[y].last().context("missing filters")?;
                let input_exp = if subpixel {
                    n.int("grid_exponent")?.try_into()?
                } else {
                    self.exp(x)?
                };
                let output_exp = self.exp(&n.outs[0])?;
                let w = &self.g.constants[&n.ins[1]];
                let physical = (ic, out);
                let (ic, out) = if n.op == "LaneConv" {
                    if groups == 1 {
                        (w.dims[2], w.dims[3])
                    } else {
                        (groups, groups)
                    }
                } else {
                    physical
                };
                ensure!(groups == 1 || (groups == ic && out == ic));
                let b = n
                    .ins
                    .get(2)
                    .map(|name| self.g.constants.get(name).context("nonconstant bias"))
                    .transpose()?;
                if let Some(b) = b {
                    ensure!(
                        b.dtype == 6 && b.dims == [out] && (b.exp.len() == 1 || b.exp.len() == out)
                    );
                }
                ensure!(w.dtype == 3 && (w.exp.len() == 1 || w.exp.len() == out));
                let ig = ic / groups;
                ensure!(
                    w.dims
                        == if groups == 1 {
                            vec![kh, kw, ig, out]
                        } else {
                            vec![kh, kw, out, 1]
                        }
                );
                let mut shifts = Vec::with_capacity(out);
                for j in 0..out {
                    let e = w.exp[j % w.exp.len()]
                        .checked_add(input_exp)
                        .context("weight exponent")?;
                    if let Some(b) = b {
                        ensure!(e == b.exp[j % b.exp.len()], "unsupported bias exponent");
                    }
                    let shift = output_exp.checked_sub(e).context("output exponent")?;
                    if shift <= 31 {
                        scale(shift, self.rounding)?;
                    }
                    shifts.push(i8::try_from(shift)? as u8);
                }
                let taps = elems(&[kh, kw, ig])?;
                let mut packed = if subpixel {
                    insert_zeros::phase_weights(w.raw, ic)
                } else {
                    w.raw.to_vec()
                };
                let tail = out % 16;
                if tail != 0 && groups == 1 && !subpixel {
                    let base = (out - tail) * taps;
                    for j in 0..tail {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                for i in 0..ig {
                                    let tap = (ky * kw + kx) * ig + i;
                                    packed[base + tap * tail + j] = w.raw[base + j * taps + tap];
                                }
                            }
                        }
                    }
                }
                // Some P4 exporters store an extreme i32 bias. If even the worst-case
                // dot product rounds to one value, encode that constant channel directly.
                let mut constant_bias = b.map(|v| v.raw.to_vec()).unwrap_or_default();
                if !subpixel {
                    for (channel, word) in constant_bias.chunks_exact_mut(4).enumerate() {
                        let bias = i64::from(i32::from_le_bytes((&*word).try_into()?));
                        let radius = i64::try_from(taps)? * 16384;
                        if shifts[channel] as i8 <= 31 && bias.abs() + radius <= i64::from(i32::MAX)
                        {
                            continue;
                        }
                        let shift = shifts[channel] as i8;
                        let quant = |v: i64| {
                            let scaled = v as f64 * 2f64.powi(-i32::from(shift));
                            (if self.rounding == Rounding::HalfEven {
                                scaled.round_ties_even()
                            } else {
                                (scaled + 0.5).floor()
                            }) as i8
                        };
                        let value = quant(bias - radius);
                        if value != quant(bias + radius) {
                            continue;
                        }
                        let base = channel / 16 * 16;
                        let lanes = (out - base).min(16);
                        for tap in 0..taps {
                            packed[base * taps + tap * lanes + (channel - base)] = 0;
                        }
                        word.copy_from_slice(&i32::from(value).to_le_bytes());
                        shifts[channel] = 0;
                    }
                }
                for &s in &shifts {
                    scale(i32::from(s as i8), self.rounding)?;
                }
                let (ic, out, groups, taps) = if n.op == "LaneConv" {
                    let (ic, filters) = physical;
                    let depthwise = groups != 1;
                    let width = if depthwise {
                        taps
                    } else {
                        elems(&[kh, kw, ic])?
                    };
                    packed = channels::weights(&packed, taps, out, width, filters)?;
                    constant_bias.resize(filters * 4, 0);
                    // Retain uniform shifts within the final S3 vector.
                    shifts.resize(filters, shifts[out - 1]);
                    (ic, filters, if depthwise { ic } else { 1 }, width)
                } else {
                    (ic, out, groups, taps)
                };
                // One scalar affine map over a whole image has only 256
                // possible inputs. Evaluate the exact quantizer at compile time.
                if (ic, out, taps) == (1, 1, 1)
                    && stride == [1, 1]
                    && pad == [0, 0]
                    && !subpixel
                    && fused.is_none()
                    && !self.joined.contains_key(x)
                {
                    let bias = if b.is_some() {
                        i32::from_le_bytes(constant_bias.as_slice().try_into()?)
                    } else {
                        0
                    };
                    ensure!(bias.unsigned_abs() <= i32::MAX as u32 - 16384);
                    let q = scale(i32::from(shifts[0] as i8), self.rounding)?;
                    let bytes = table(&|v| {
                        let value = q.apply(bias + i32::from(v) * i32::from(packed[0] as i8));
                        if relu { value.max(0) } else { value }
                    });
                    return Ok(vec![Op::Lut {
                        src,
                        dst,
                        table: self.store_table(&bytes)?,
                    }]);
                }
                // Image strips read three adjacent pixels and can store an
                // eight-lane final block without padding the output tensor.
                let image = matches!(ic, 1 | 3) && [kh, kw] == [3, 3] && out.is_multiple_of(8);
                let pointwise_tail =
                    [kh, kw] == [1, 1] && ic.is_multiple_of(16) && matches!(out % 16, 4 | 8);
                // Short tails in a dense head otherwise fall back to a
                // scalar pass for every pixel. Limit padding to large banks.
                let short_tail = matches!([kh, kw], [3, 3] | [1, 1])
                    && out >= 48
                    && (2..8).contains(&(out % 16))
                    && (taps <= nomi::qgraph::PATCH_CAPACITY || (ic.is_multiple_of(16) && kh == 3));
                // A single input vector needs no patch. Expand only the
                // incomplete output vector of a small classifier head.
                let vector_head = [kh, kw] == [1, 1]
                    && hwc[..2] == [1, 1]
                    && ic.is_multiple_of(16)
                    && (9..16).contains(&out);
                // Amortize the padded filter over at least a vector's worth
                // of pixels. A single score needs only the compact weights.
                let narrow_head = [kh, kw] == [1, 1]
                    && stride == [1, 1]
                    && hwc[0].saturating_mul(hwc[1]) >= 16
                    && ic.is_multiple_of(16)
                    && ic <= nomi::qgraph::PATCH_CAPACITY
                    && out <= 2;
                // A single output dot has contiguous weights. Both PIE
                // backends reduce it directly in a 40-bit accumulator.
                let scalar_dot =
                    out == 1 && [kh, kw] == [1, 1] && hwc[..2] == [1, 1] && ic.is_multiple_of(16);
                // Direct P4 strips rotate the input at each pixel. Limit the
                // padded weights to row widths and tails the kernel accepts.
                let uneven = self.rounding == Rounding::HalfEven
                    && out >= 16
                    && matches!(out % 16, 0 | 1)
                    && taps <= nomi::qgraph::PATCH_CAPACITY
                    && ((matches!([kh, kw], [1, 1] | [3, 3]) && ic > 16 && ic % 16 == 1)
                        || [kh, kw, ic] == [7, 7, 3]);
                let aligned = !subpixel
                    && groups == 1
                    && !scalar_dot
                    && (vector_head
                        || narrow_head
                        || short_tail
                        || uneven
                        || (out <= 16 || image || pointwise_tail) && taps <= 144)
                    && (!ic.is_multiple_of(16) || !out.is_multiple_of(16))
                    && !self.joined.contains_key(x);
                if aligned {
                    let block_bytes = taps.next_multiple_of(16) * 16;
                    let mut padded = vec![0; out.div_ceil(16) * block_bytes];
                    // ESP-DL already groups full filters in blocks of sixteen.
                    for (block, dest) in padded.chunks_exact_mut(block_bytes).enumerate() {
                        let first = block * 16;
                        let lanes = (out - first).min(16);
                        let source = &packed[first * taps..(first + lanes) * taps];
                        for (row, dst) in source.chunks_exact(lanes).zip(dest.chunks_exact_mut(16))
                        {
                            dst[..lanes].copy_from_slice(row);
                        }
                    }
                    packed = padded;
                }
                let zeros;
                let raw = if b.is_some() {
                    constant_bias.as_slice()
                } else {
                    zeros = vec![0; out.checked_mul(4).context("bias size")?];
                    &zeros
                };
                let repeated;
                let b = if subpixel {
                    repeated = raw.repeat(2);
                    shifts.extend_from_within(..);
                    repeated.as_slice()
                } else {
                    raw
                };
                let pointwise_limit =
                    [kh, kw] == [1, 1] && !subpixel && !self.joined.contains_key(x);
                let biases = if self.rounding == Rounding::HalfUp
                    && ([kh, kw] == [3, 3] || pointwise_limit)
                    && groups == 1
                    && ic.is_multiple_of(16)
                    && out.is_multiple_of(16)
                {
                    let mut records = energy::bias_records(b, &packed, &shifts, pointwise_limit);
                    if pointwise_limit
                        && hwc[..2] == [1, 1]
                        && pad == [0, 0]
                        && stride == [1, 1]
                        && ic >= 256
                    {
                        energy::add_spill_interval(&mut records, &packed, ic);
                    }
                    self.store(&records, 4)?
                } else {
                    self.store(b, 4)?
                };
                let weights = self.store(&packed, 16)?;
                let shifts = if let Some(&span) = self.shifts.get(&shifts) {
                    span
                } else {
                    let span = self.store(&shifts, 1)?;
                    self.shifts.insert(shifts, span);
                    span
                };
                let lut = if let Some(f) = fused {
                    Some(self.activation_table(f, relu)?)
                } else if relu {
                    Some(self.store_table(&table(&|v| v.max(0)))?)
                } else {
                    None
                };
                if subpixel {
                    return insert_zeros::project_rows(hwc, src, dst, weights, biases, shifts, lut);
                }
                if let Some(joined) = self.joined.get(x) {
                    let mut sources = [Span { start: 0, len: 0 }; 4];
                    let mut channels = [0; 4];
                    for (i, name) in joined.parts.iter().enumerate() {
                        sources[i] = self.spans[name];
                        channels[i] = self.shapes[name][3].try_into()?;
                    }
                    ops.push(Op::JoinedPointwise {
                        sources,
                        channels,
                        upsample: joined.upsample,
                        spatial: [hwc[0], hwc[1]],
                        dst,
                        weights,
                        bias: biases,
                        shifts,
                        lut,
                    });
                } else {
                    ops.push(if aligned {
                        Op::AlignedConv {
                            src,
                            dst,
                            weights,
                            bias: biases,
                            shifts,
                            hwc,
                            kernel: kernel.map(|n| n as u32),
                            stride: stride.map(|n| n as u32),
                            pad: pad.map(|n| n as u32),
                            groups: groups.try_into()?,
                            lut,
                        }
                    } else {
                        Op::Conv {
                            src,
                            dst,
                            weights,
                            bias: biases,
                            shifts,
                            hwc,
                            kernel: kernel.map(|n| n as u32),
                            stride: stride.map(|n| n as u32),
                            pad: pad.map(|n| n as u32),
                            groups: groups.try_into()?,
                            lut,
                        }
                    });
                }
            }
            "FrameTail" => {
                let d = &self.shapes[y];
                self.add_copy(
                    &mut ops,
                    (x, y),
                    d,
                    &strides(&shape)?,
                    &strides(d)?,
                    (elems(&shape)? - elems(d)?, 0),
                )?;
            }
            "SpatialPad" => {
                let p = n.ints("pads")?;
                let write = strides(&self.shapes[y])?;
                let offset = if shape.len() == 3 {
                    usize::try_from(p[1])? * write[1]
                } else {
                    usize::try_from(p[0])? * write[1] + usize::try_from(p[1])? * write[2]
                };
                ops.push(Op::Fill {
                    dst,
                    value: n.int("value")?.try_into()?,
                });
                self.add_copy(
                    &mut ops,
                    (x, y),
                    &shape,
                    &strides(&shape)?,
                    &write,
                    (0, offset),
                )?;
            }
            "AveragePool" => {
                let (k, s, p) = geometry(n)?;
                ensure!(p == [0, 0], "padded average pool");
                ops.push(Op::AveragePool {
                    src,
                    dst,
                    hwc: if shape.len() == 3 {
                        [1, shape[1].try_into()?, shape[2].try_into()?]
                    } else {
                        conv_hw()?
                    },
                    kernel: k.map(|v| v as u32),
                    stride: s.map(|v| v as u32),
                    factor: (1. / elems(&k)? as f32) * 2f32.powi(self.exp(x)? - self.exp(y)?),
                });
            }
            "Mul" if !self.g.constants.contains_key(&n.ins[1]) => {
                let b = &n.ins[1];
                let shift = self.exp(y)? - self.exp(x)? - self.exp(b)?;
                scale(shift, self.rounding)?;
                ops.push(Op::Mul {
                    left: src,
                    right: self.spans[b],
                    dst,
                    shift: shift.try_into()?,
                });
            }
            "GlobalAveragePool" | "ReduceMean" => {
                let channels = *shape.last().context("pool channels")?;
                let area = elems(&shape)? / channels;
                let factor = (1. / area as f32) * 2f32.powi(self.exp(x)? - self.exp(y)?);
                ensure!(factor.is_finite());
                ops.push(Op::GlobalAverage { src, dst, factor });
            }
            "PRelu" => {
                let alpha = &self.g.constants[&n.ins[1]];
                let positive = self.exp(y)? - self.exp(x)?;
                let negative = positive - alpha.exp[0];
                scale(negative, self.rounding)?;
                scale(positive, self.rounding)?;
                ops.push(Op::PRelu {
                    src,
                    dst,
                    alpha: self.store(alpha.raw, 1)?,
                    positive: positive.try_into()?,
                    negative: negative.try_into()?,
                });
            }
            "InsertZeros" => {
                let (factors, _) = insert_zeros::geometry(n, shape.len())?;
                let mut write = strides(&self.shapes[y])?;
                for (i, factor) in factors.iter().enumerate() {
                    if shape[i + 1] > 1 {
                        write[i + 1] = write[i + 1]
                            .checked_mul(*factor)
                            .context("InsertZeros stride")?;
                    }
                }
                ops.push(Op::PadCopy {
                    src: Span { start: 0, len: 0 },
                    dst,
                    prefix: 0,
                });
                self.add_copy(&mut ops, (x, y), &shape, &strides(&shape)?, &write, (0, 0))?;
            }
            "Swish" | "Gelu" | "HardSwish" | "HardSigmoid" | "Sigmoid" | "LeakyRelu" | "LUT"
            | "SigmoidProduct" => {
                ops.push(Op::Lut {
                    src,
                    dst,
                    table: self.activation_table(n, false)?,
                });
            }
            "RequantizeLinear" | "Mul" | "Relu" => {
                let mut shift = self.exp(y)? - self.exp(x)?;
                let mut factor = 1i32;
                if n.op == "Mul" {
                    let t = &self.g.constants[&n.ins[1]];
                    ensure!(t.raw.len() == 1 && t.dtype == 3);
                    factor = i32::from(t.raw[0] as i8);
                    shift -= self.exp(&n.ins[1])?;
                }
                let q = scale(shift, self.rounding)?;
                let relu = n.op == "Relu";
                let bytes = table(&|v| {
                    let code = if relu { v.max(0) } else { v };
                    q.apply(i32::from(code) * factor)
                });
                ops.push(Op::Lut {
                    src,
                    dst,
                    table: self.store_table(&bytes)?,
                });
            }
            "Add" => {
                ensure!(
                    self.exp(x)? == self.exp(&n.ins[1])?,
                    "mixed Add input scales"
                );
                // ESP-DL elemwise_add adds the two integer codes with saturation,
                // including when the exporter changes the output exponent.
                if let Some(t) = self.g.constants.get(&n.ins[1]) {
                    let values = self.store(t.raw, 1)?;
                    ops.push(Op::AddConstant { src, dst, values });
                } else {
                    ops.push(Op::Add {
                        left: src,
                        right: self.spans[&n.ins[1]],
                        dst,
                    });
                }
            }
            "Concat" | "Split" => {
                let concat = n.op == "Concat";
                let (whole, parts) = if concat { (y, &n.ins) } else { (x, &n.outs) };
                let s = &self.shapes[whole];
                let a = axis(n.int("axis")?, s.len())?;
                let block = elems(&s[a..])?;
                let outer = elems(&s[..a])?;
                let mut offset = 0;
                for part in parts {
                    ensure!(self.exp(part)? == self.exp(whole)?);
                    let len = elems(&self.shapes[part][a..])?;
                    if concat {
                        self.add_copy(
                            &mut ops,
                            (part, whole),
                            &[outer, len],
                            &[len, 1],
                            &[block, 1],
                            (0, offset),
                        )?;
                    } else {
                        self.add_copy(
                            &mut ops,
                            (whole, part),
                            &[outer, len],
                            &[block, 1],
                            &[len, 1],
                            (offset, 0),
                        )?;
                    }
                    offset += len;
                }
            }
            "Reshape" | "Squeeze" | "Unsqueeze" | "Flatten" => {
                self.add_copy(&mut ops, (x, y), &[elems(&shape)?], &[1], &[1], (0, 0))?
            }
            "PackTranspose" => {
                let [1, heads, rows, cols] = shape[..] else {
                    bail!("expected batched matrices")
                };
                let dims = [heads, rows / 16, cols, 16];
                self.add_copy(
                    &mut ops,
                    (x, y),
                    &dims,
                    &[rows * cols, 16 * cols, 1, cols],
                    &strides(&dims)?,
                    (0, 0),
                )?;
            }
            "Transpose" => {
                let s = strides(&shape)?;
                let p = n
                    .ints("perm")?
                    .iter()
                    .map(|&i| axis(i, s.len()).map(|i| s[i]))
                    .collect::<Result<Vec<_>>>()?;
                let d = &self.shapes[y];
                // Split the value channels into vectors during the existing
                // transpose. Only the consuming attention may observe this
                // private layout, including through aliases and graph outputs.
                if let &[1, heads, tokens, width] = d.as_slice()
                    && matches!((self.g.vals[x].dtype, width), (3, 64) | (5, 24))
                    && shape == [1, tokens, heads, width]
                    && p == [elems(d)?, width, heads * width, 1]
                    && self.private_attention_operand(y, 2)
                {
                    let lanes = if self.g.vals[x].dtype == 5 { 8 } else { 16 };
                    let dims = [heads * (width / lanes), tokens, lanes];
                    self.add_copy(
                        &mut ops,
                        (x, y),
                        &dims,
                        &[lanes, heads * width, 1],
                        &strides(&dims)?,
                        (0, 0),
                    )?;
                    self.blocked_values.insert(y.clone());
                } else {
                    self.add_copy(&mut ops, (x, y), d, &p, &strides(d)?, (0, 0))?;
                }
            }
            "Slice" => {
                let starts = self.g.constants[&n.ins[1]].ints()?;
                let axes = shape::slice_axes(&self.g, n, starts.len())?;
                let s = strides(&shape)?;
                let mut offset = 0;
                for (start, ax) in starts.into_iter().zip(axes) {
                    let a = axis(ax, shape.len())?;
                    offset += shape::slice_bound(start, shape[a]) * s[a];
                }
                let d = &self.shapes[y];
                self.add_copy(&mut ops, (x, y), d, &s, &strides(d)?, (offset, 0))?;
            }
            "MaxPool" => {
                ensure!(self.exp(x)? == self.exp(y)?, "max pool changes scale");
                let (kernel, stride, pad) = geometry(n)?;
                ops.push(Op::Pool {
                    src,
                    dst,
                    hwc: conv_hw()?,
                    kernel: kernel.map(|x| x as u32),
                    stride: stride.map(|x| x as u32),
                    pad: pad.map(|x| x as u32),
                });
            }
            "Resize" => {
                ensure!(self.exp(x)? == self.exp(y)?);
                let factor = (self.shapes[y][1] / shape[1]).try_into()?;
                ops.push(if factor == 2 {
                    Op::Upsample2x {
                        src,
                        dst,
                        hwc: conv_hw()?,
                    }
                } else {
                    Op::UpsampleNearest {
                        src,
                        dst,
                        hwc: conv_hw()?,
                        factor,
                    }
                });
            }
            "MatMul" => {
                let b = &n.ins[1];
                let br = &self.shapes[b];
                let k = shape[shape.len() - 1];
                let m = shape[shape.len() - 2];
                let cols = br[br.len() - 1];
                let shift = self.exp(y)? - self.exp(x)? - self.exp(b)?;
                scale(shift, self.rounding)?;
                let layout = n
                    .attrs
                    .get("input1_layout")
                    .map(|_| n.text("input1_layout"))
                    .transpose()?
                    .unwrap_or("packed");
                ensure!(
                    matches!(layout, "packed" | "native_kn") && n.text("activation")? == "Linear"
                );
                ops.push(Op::MatMul {
                    left: src,
                    right: self.spans[b],
                    dst,
                    m: m.try_into()?,
                    k: k.try_into()?,
                    n: cols.try_into()?,
                    shift: shift.try_into()?,
                    packed: layout == "packed",
                });
            }
            "Softmax" => {
                ensure!(fused.is_some(), "softmax must feed a single QuantizeLinear");
                ensure!(axis(n.int("axis")?, shape.len())? + 1 == shape.len());
                let input_scale = 2f32.powi(self.exp(x)?);
                let mut bytes = Vec::new();
                for i in 0..256 {
                    bytes.extend((-(i as f32) * input_scale).exp().to_le_bytes());
                }
                ops.push(Op::Softmax {
                    src,
                    dst,
                    width: shape[shape.len() - 1].try_into()?,
                    exp_table: self.store(&bytes, 4)?,
                    inv_output_scale: 2f32.powi(-self.exp(y)?),
                });
            }
            op => bail!("unsupported {op}"),
        }
        Ok(ops)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PlanMode {
    Full,
    Small,
    Stream,
    Budget(u32),
    StreamBudget(u32),
}

pub fn compile(
    data: &[u8],
    chip: &str,
    mode: PlanMode,
    report_path: Option<&std::path::Path>,
) -> Result<Vec<u8>> {
    compile_graph(reader::parse(data)?, chip, mode, report_path)
}

fn compile_graph(
    g: Graph<'_>,
    chip: &str,
    mode: PlanMode,
    report_path: Option<&std::path::Path>,
) -> Result<Vec<u8>> {
    // The regular kernels can save much more time than the band work costs.
    // Keep the original graph for a compact-layout retry only on an explicit
    // budget. Cloning the metadata does not copy constant tensor payloads.
    let retry = matches!(mode, PlanMode::Budget(_) | PlanMode::StreamBudget(_)).then(|| g.clone());
    compile_layout(g, chip, mode, report_path, retry)
}

fn compile_layout<'a>(
    mut g: Graph<'a>,
    chip: &str,
    mode: PlanMode,
    report_path: Option<&std::path::Path>,
    retry: Option<Graph<'a>>,
) -> Result<Vec<u8>> {
    let small = mode != PlanMode::Full;
    let stream = mode == PlanMode::Stream;
    let stream_bands = matches!(mode, PlanMode::StreamBudget(_));
    // Leave room for runtime allocations on the reference configurations.
    let limit = match mode {
        PlanMode::Budget(n) | PlanMode::StreamBudget(n) => Some(n),
        PlanMode::Small => Some(if chip == "s3" { 15 << 19 } else { 63 << 19 }),
        _ => None,
    };
    let rounding = match chip {
        "s3" => Rounding::HalfUp,
        "p4" => Rounding::HalfEven,
        _ => bail!("target must be s3 or p4"),
    };
    let imported_nodes = g.nodes.len();
    normalize::normalize(&mut g)?;
    for n in &g.nodes {
        ensure!(
            !n.ins.is_empty() && !n.outs.is_empty(),
            "{} has no input or output",
            n.name
        );
        for name in n.ins.iter().filter(|v| !v.is_empty()).chain(&n.outs) {
            ensure!(
                g.vals.contains_key(name) || g.constants.contains_key(name),
                "missing tensor metadata for {name} in {}",
                n.name
            );
        }
    }
    ensure!(
        g.outputs
            .iter()
            .all(|v| g.vals.get(v).is_some_and(|t| matches!(t.dtype, 3 | 5))),
        "quantized pack outputs must be INT8 or INT16"
    );
    let mut shapes = shape::infer(&g)?;
    normalize::pack_transposes(&mut g, &shapes)?;
    temporal::trim(&mut g, &mut shapes)?;
    normalize::fold_sigmoid_products(&mut g)?;
    if small {
        normalize::schedule_widening(&mut g);
    }
    if rounding == Rounding::HalfEven {
        reduce::fold(&mut g, &shapes);
    }
    insert_zeros::fuse(&mut g, &shapes)?;
    let fast = !small || retry.is_some();
    if fast {
        shuffle::fold(&mut g, &mut shapes)?;
        channels::align(&mut g, &mut shapes)?;
    }
    let (joined, skip) = joined_inputs(&g, &shapes)?;
    let steps: Vec<_> = steps(&g)
        .into_iter()
        .filter(|s| !skip.contains(&s.n.outs[0]))
        .collect();
    // Own node descriptions so placement and lowering can mutate the weight bank.
    let scheduled: Vec<_> = steps
        .iter()
        .map(|s| (s.n.clone(), s.fused.cloned()))
        .collect();
    let mut ends = HashMap::new();
    for (i, s) in steps.iter().enumerate() {
        for v in &s.n.ins {
            if let Some(parts) = joined.get(v) {
                for p in &parts.parts {
                    ends.insert(p.clone(), i);
                }
            } else {
                ends.insert(v.clone(), i);
            }
        }
    }
    for v in &g.outputs {
        ends.insert(v.clone(), steps.len());
    }
    let tensor_bytes = |v: &str| -> Result<u32> {
        let width = match g.vals.get(v).context("missing tensor metadata")?.dtype {
            3 => 1,
            5 => 2,
            1 | 6 => 4,
            _ => bail!("unsupported materialized tensor type for {v}"),
        };
        Ok(elems(&shapes[v])?
            .checked_mul(width)
            .context("tensor bytes")?
            .try_into()?)
    };
    let mut names = vec![g.input.clone()];
    let mut life = vec![Lifetime {
        first: 0,
        last: *ends.get(&g.input).context("unused input")?,
        len: tensor_bytes(&g.input)?,
    }];
    let input_bytes = life[0].len;
    let mut stateful = false;
    for (i, s) in steps.iter().enumerate() {
        // The previous invocation's suffix is read before the current
        // output is written. No other tensor may reuse it between runs.
        let persistent = s.n.op == "StreamingCache";
        stateful |= persistent;
        for v in s.outputs() {
            names.push(v.clone());
            life.push(Lifetime {
                first: if persistent { 0 } else { i },
                last: if persistent {
                    steps.len()
                } else {
                    *ends.get(v).unwrap_or(&i)
                },
                len: tensor_bytes(v)?,
            });
        }
    }
    let mut placement = arena::plan(&life)?;
    // If the usual small rewrites still exceed an explicit limit, the
    // band scheduler needs the original, complete logical tensor sizes.
    let unshared = (stream_bands || matches!(mode, PlanMode::Budget(n) if n < placement.0))
        .then(|| life.clone());
    let mut splits = output_split::candidates(&g, &shapes, &steps)?;
    let ids: HashMap<_, _> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let mut owners: Vec<_> = (0..life.len()).collect();
    let mut skip_views = HashSet::new();
    for (i, step) in steps.iter().enumerate() {
        if !views::same_bytes(&g, &shapes, step)? {
            continue;
        }
        let view = ids[step.outputs()[0].as_str()];
        let root = owners[ids[step.n.ins[0].as_str()]];
        if life[root].len != life[view].len {
            continue;
        }
        let mut shared = life.clone();
        shared[root].last = shared[root].last.max(shared[view].last);
        shared[view].len = 0;
        let layout = arena::plan(&shared)?;
        if layout.0 <= placement.0 {
            owners[view] = root;
            life = shared;
            placement = layout;
            skip_views.insert(i);
        }
    }
    // A projection followed by a separate, channel-wise bias must still
    // round and saturate before the addition. If the intermediate dies
    // here, update its storage rather than keeping two full score arrays.
    let mut bias_updates = Vec::new();
    for (i, pair) in steps.windows(2).enumerate() {
        let at = i + 1;
        let add = &pair[1];
        let ([source], [input, constant], [output]) =
            (pair[0].outputs(), add.n.ins.as_slice(), add.outputs())
        else {
            continue;
        };
        if pair[0].n.op != "Gemm"
            || add.n.op != "Add"
            || add.fused.is_some()
            || source != input
            || shapes[source] != shapes[output]
            || !g.constants.get(constant).is_some_and(|b| {
                b.dims.as_slice() == &shapes[source][shapes[source].len() - 1..]
                    && b.dtype == g.vals[source].dtype
                    && b.dtype == g.vals[output].dtype
            })
        {
            continue;
        }
        let (src, dst) = (ids[source.as_str()], ids[output.as_str()]);
        if owners[src] != src || life[src].last != at || life[src].len != life[dst].len {
            continue;
        }
        let mut shared = life.clone();
        shared[src].last = shared[dst].last;
        shared[dst].len = 0;
        let layout = arena::plan(&shared)?;
        if layout.0 < placement.0 {
            for owner in &mut owners {
                if *owner == dst {
                    *owner = src;
                }
            }
            life = shared;
            placement = layout;
            bias_updates.push((src, dst, at));
        }
    }
    // Row masks, projections and last-axis normalization never mix frames.
    // Share a pair of temporary bands before trying the convolution tiler.
    let mut sequences = HashMap::new();
    let active: Vec<_> = (0..steps.len())
        .filter(|i| !skip_views.contains(i))
        .collect();
    for window in active.windows(3).filter(|w| steps[w[0]].n.op == "Mul") {
        let at = window[0];
        let mut candidate = life.clone();
        if let Some(sequence) =
            frames::Sequence::plan(window, &steps, &g, &shapes, &ids, &owners, &mut candidate)
        {
            let layout = arena::plan_vectors(&candidate)?;
            if layout.0 < placement.0 {
                sequences.insert(at, sequence);
                life = candidate;
                placement = layout;
            }
        }
    }
    let mut candidates = Vec::new();
    if small {
        for (i, pair) in steps.windows(2).enumerate() {
            if let Some(tile) = tiles::Pair::candidate(
                pair,
                &shapes,
                &joined,
                &ids,
                &g.input,
                if stream { 4 } else { 8 },
            )? && life[tile.middle].last == i + 1
                && tile.scratch < life[tile.middle].len
            {
                splits.remove(&(i + 1));
                candidates.push((i, tile));
            }
        }
    }
    // A materialized split can be cheaper to place when its branches have very
    // different lifetimes. Try the largest copies first and keep each rewrite
    // only while it fits the existing peak.
    let mut choices: Vec<_> = splits.drain().collect();
    choices.sort_by_key(|&i| {
        (
            std::cmp::Reverse(life[ids[steps[i].outputs()[0].as_str()]].len),
            i,
        )
    });
    for i in choices {
        let mut direct = life.clone();
        direct[ids[steps[i].outputs()[0].as_str()]].len = 0;
        for part in steps[i + 1].outputs() {
            direct[ids[part.as_str()]].first = i;
        }
        let layout = arena::plan(&direct)?;
        if layout.0 <= placement.0 {
            life = direct;
            placement = layout;
            splits.insert(i);
        }
    }
    let mut tiled = std::collections::BTreeMap::new();
    let mut input_view = None;
    if small {
        // The two largest intermediates can tie at distinct high-water marks.
        // Keep the full-frame plan if the resulting placement does not shrink.
        let max_len = candidates.iter().map(|(_, t)| life[t.middle].len).max();
        let mut striped = life.clone();
        let mut skip = None;
        for (i, tile) in candidates {
            if skip == Some(i) || Some(life[tile.middle].len) != max_len {
                continue;
            }
            striped[tile.middle].len = tile.scratch;
            striped[tile.output].first = i;
            let src = &steps[i].n.ins[0];
            let inputs = joined
                .get(src)
                .map(|j| j.parts.as_slice())
                .unwrap_or(std::slice::from_ref(src));
            for v in inputs {
                let id = ids[v.as_str()];
                striped[id].last = striped[id].last.max(i + 1);
                let root = owners[id];
                striped[root].last = striped[root].last.max(i + 1);
            }
            tiled.insert(i, tile);
            skip = Some(i + 1);
        }
        let input_height = if stream {
            (*shapes[&g.input]
                .get(1)
                .context("stream input requires NHWC shape")?)
            .try_into()?
        } else {
            0
        };
        if stream {
            let tile = tiled
                .get(&0)
                .context("stream input requires a tiled convolution pair at graph entry")?;
            ensure!(
                steps[0].n.ins[0] == g.input && life[0].last == 0 && !owners[1..].contains(&0),
                "stream input must be consumed only by the entry convolution"
            );
            striped[0].len = tile.input_band_bytes(input_height)?;
        }
        let plan = if stream {
            arena::plan_stream
        } else {
            arena::plan
        };
        let mut candidate = plan(&striped)?;
        if !stream
            && let Some(tile) = tiled.get(&0)
            && steps[0].n.ins[0] == g.input
            && life[0].last == 0
            && tile.can_reuse_image(shapes[&g.input][1].try_into()?)?
        {
            let mut shared = striped.clone();
            shared[0].last = shared[0].last.max(shared[tile.output].last);
            shared[tile.output].len = 0;
            let mut layout = arena::plan(&shared)?;
            if layout.0 < candidate.0 {
                layout.1[tile.output] = Span {
                    start: layout.1[0].start,
                    len: striped[tile.output].len,
                };
                input_view = Some(tile.output);
                candidate = layout;
                striped = shared;
            }
        }
        // Keep the normal layout if it fits. Otherwise try scoring bands
        // before spending any free space on wider entry convolutions.
        if !stream_bands && let Some(limit) = limit.filter(|&n| n < placement.0) {
            for window in active.windows(6) {
                if candidate.0 <= limit {
                    break;
                }
                let at = window[0];
                let Some(seq) = sequences.get(&at) else {
                    continue;
                };
                let mut proposal = striped.clone();
                if let Some(sequence) =
                    seq.with_selection(window, &steps, &shapes, &ids, &owners, &mut proposal)
                {
                    let mut layout = arena::plan_vectors(&proposal)?;
                    if layout.0 < candidate.0 && layout.0 < placement.0 {
                        if let Some(view) = input_view {
                            layout.1[view] = Span {
                                start: layout.1[0].start,
                                len: life[view].len,
                            };
                        }
                        sequences.insert(at, sequence);
                        striped = proposal;
                        candidate = layout;
                    }
                }
            }
        }
        // Spend unused space under the same certified peak on wider strips.
        // Fewer bands lower plan size, halo recomputation and RTOS callbacks.
        for (&index, tile) in &mut tiled {
            while let Some(wider) = tile.widen() {
                if input_view == Some(tile.output)
                    && !wider.can_reuse_image(shapes[&g.input][1].try_into()?)?
                {
                    break;
                }
                if stream && index == 0 {
                    striped[0].len = wider.input_band_bytes(input_height)?;
                }
                striped[tile.middle].len = wider.scratch;
                let mut layout = plan(&striped)?;
                if layout.0 > candidate.0 {
                    if stream && index == 0 {
                        striped[0].len = tile.input_band_bytes(input_height)?;
                    }
                    striped[tile.middle].len = tile.scratch;
                    break;
                }
                if let Some(view) = input_view {
                    layout.1[view] = Span {
                        start: layout.1[0].start,
                        len: life[view].len,
                    };
                }
                *tile = wider;
                candidate = layout;
            }
        }
        if stream || candidate.0 < placement.0 {
            placement = candidate;
            life = striped;
        } else {
            tiled.clear();
            input_view = None;
        }
    }
    // Small tensors can move an entire chain of producers and consumers
    // off PIE boundaries. Keep full-frame hot paths aligned even when
    // no channel-padding pass was needed. Keep explicit limits binding.
    if fast && placement.1.iter().any(|s| s.start % 16 != 0) {
        let mut vectors = arena::plan_vectors(&life)?;
        let lanes = g.nodes.iter().any(|n| n.op == "LaneConv");
        let fits = matches!(mode, PlanMode::Budget(n) if vectors.0 <= n);
        if lanes || fits || !small {
            if let Some(view) = input_view {
                vectors.1[view] = Span {
                    start: vectors.1[0].start,
                    len: placement.1[view].len,
                };
            }
            placement = vectors;
        }
    }
    // When the logits alone fill the arena, placing the last projection's
    // input alongside them cannot work. Reuse the first output row only
    // for a private input with no outstanding aliases.
    let mut expansion = None;
    if let PlanMode::Budget(limit) = mode
        && placement.0 > limit
        && retry.is_some()
        && input_view.is_none()
        && let Some(&(dst, _, bias)) = bias_updates.last()
        && bias + 1 == steps.len()
        && life[dst].len <= limit
        && let input = &steps[bias - 1].n.ins[0]
        && let Some(&src) = ids.get(input.as_str())
        && let Some(recycled) =
            frames::reuse_prefix(src, dst, bias - 1, &shapes[input], &owners, &life)
    {
        let layout = arena::plan_vectors(&recycled)?;
        if layout.0 <= limit && layout.1[src].start == layout.1[dst].start {
            life = recycled;
            placement = layout;
            expansion = Some((src, dst, bias - 1));
        }
    }
    let ordinary = placement.0;
    if let Some(original) = unshared
        && (stream_bands || matches!(mode, PlanMode::Budget(n) if ordinary > n))
        && !(tiled.is_empty()
            && skip_views.is_empty()
            && sequences.is_empty()
            && splits.is_empty()
            && bias_updates.is_empty())
    {
        life = original;
        placement = arena::plan(&life)?;
        tiled.clear();
        splits.clear();
        bias_updates.clear();
        sequences.clear();
        skip_views.clear();
        input_view = None;
        owners = (0..life.len()).collect();
    }
    let (mut peak, mut spans) = placement;
    for (i, &owner) in owners.iter().enumerate() {
        if i != owner {
            spans[i] = spans[owner];
        }
    }
    if let Some(view) = input_view {
        for owner in &mut owners {
            if *owner == view {
                *owner = 0;
            }
        }
    }
    let mut report = report_path.map(|path| {
        let rows: Vec<_> = names
            .iter()
            .zip(&life)
            .zip(&spans)
            .enumerate()
            .map(|(owner, ((name, &life), &span))| arena::Binding {
                name,
                owner: owners[owner],
                offset: 0,
                span,
                life,
            })
            .collect();
        let mut layout = arena::report("i8", peak, &rows);
        if let Some((src, dst, last_read)) = expansion {
            layout["expansion"] = serde_json::json!({"src":src,"dst":dst,"last_read":last_read});
        }
        if !bias_updates.is_empty() {
            layout["bias_updates"] = bias_updates.iter().map(|&(src, dst, last_read)| {
                serde_json::json!({"src": src, "dst": dst, "last_read": last_read})
            }).collect();
        }
        (path, layout)
    });
    let mut c = Compiler {
        g,
        shapes,
        spans: names.into_iter().zip(spans).collect(),
        weights: vec![],
        shifts: HashMap::new(),
        tables: HashMap::new(),
        table_group: 0,
        attention_exp: None,
        blocked_values: HashSet::new(),
        blocked_keys: HashSet::new(),
        sigmoid_tables: HashMap::new(),
        rounding,
        joined,
    };
    let mut ops = vec![];
    let try_bands = (stream_bands || limit.is_some_and(|n| peak > n))
        && !stateful
        && splits.is_empty()
        && tiled.is_empty()
        && sequences.is_empty()
        && skip_views.is_empty();
    let mut groups = vec![];
    let mut extended = false;
    let mut i = 0;
    while i < scheduled.len() {
        if skip_views.contains(&i) {
            i += 1;
            continue;
        }
        let (n, f) = &scheduled[i];
        let lowered = c
            .lower(n, f.as_ref())
            .with_context(|| format!("{} ({})", n.name, n.op))?;
        if expansion.is_some_and(|(_, _, step)| step == i)
            && !matches!(lowered.as_slice(), [op] if op.expands_prefix())
        {
            // A different kernel layout must use the compact retry, where
            // prefix reuse is disabled.
            drop(c);
            return compile_layout(
                retry.context("missing compact retry")?,
                chip,
                mode,
                report_path,
                None,
            );
        }
        if try_bands {
            groups.push(lowered.clone());
        }
        if let Some(sequence) = sequences.get(&i) {
            sequence.emit(&mut c, &scheduled, lowered, &mut ops)?;
            extended = true;
            i = sequence.end + 1;
        } else if splits.contains(&i) {
            let [producer] = lowered.as_slice() else {
                bail!("expected one split producer")
            };
            let (split, _) = &scheduled[i + 1];
            let whole = &split.ins[0];
            let mut parts = Vec::with_capacity(split.outs.len());
            for name in &split.outs {
                ensure!(
                    c.exp(whole)? == c.exp(name)?,
                    "split changes activation scale"
                );
                parts.push((c.spans[name], c.shapes[name][3].try_into()?));
            }
            output_split::emit(producer, &parts, &mut ops)?;
            i += 2;
        } else if let Some(&tile) = tiled.get(&i) {
            let (next, act) = &scheduled[i + 1];
            let second = c.lower(next, act.as_ref())?;
            let [a] = lowered.as_slice() else {
                bail!("expected one producer")
            };
            let [b] = second.as_slice() else {
                bail!("expected one consumer")
            };
            tile.emit(
                a,
                b,
                c.spans[&f.as_ref().unwrap_or(n).outs[0]],
                stream && i == 0,
                &mut ops,
            )?;
            i += 2;
        } else {
            for op in lowered {
                extended |= matches!(
                    op,
                    Op::Tensor(_)
                        | Op::Transformer(_)
                        | Op::Attention(_)
                        | Op::Detector(_)
                        | Op::BlockedAttention(_)
                        | Op::BlockedKeyValueAttention(_)
                );
                ops.extend(postcard::to_allocvec(&op)?);
            }
            i += 1;
        }
    }
    let mut streamed = stream;
    if try_bands
        && let Some(plan) = bands::plan(
            &c,
            &scheduled,
            groups,
            limit.unwrap(),
            report_path.is_some(),
            stream_bands,
        )?
    {
        peak = plan.peak;
        ops = plan.ops;
        c.spans.extend(plan.spans);
        report = report_path.zip(plan.report);
        streamed = stream_bands;
    }
    if let PlanMode::Budget(n) | PlanMode::StreamBudget(n) = mode {
        let fits = peak <= n && streamed == stream_bands;
        if !fits && let Some(original) = retry {
            drop(c);
            return compile_layout(original, chip, mode, report_path, None);
        }
        ensure!(
            fits,
            "no supported band plan fits {n} bytes (ordinary plan uses {ordinary})"
        );
    }
    let mut outs = c.g.outputs.clone();
    let det = ["box0", "score0", "box1", "score1", "box2", "score2"];
    if outs.len() == 6 && det.iter().all(|s| outs.iter().any(|v| v == s)) {
        outs = det.iter().map(|s| s.to_string()).collect();
    }
    let input = if streamed {
        Span {
            start: input_bytes,
            len: 0,
        }
    } else {
        c.spans[&c.g.input]
    };
    let typed = c.g.vals[&c.g.input].dtype == 5 || outs.iter().any(|v| c.g.vals[v].dtype == 5);
    let descriptor = |name: &str| -> Result<u32> {
        let exp = c.exp(name)?;
        ensure!((-126..=126).contains(&exp));
        Ok(if typed {
            (exp as u16 as u32) | (u32::from(c.g.vals[name].dtype == 5) << 16)
        } else {
            exp as u32
        })
    };
    let mut blob = MAGIC.to_vec();
    for v in [
        peak,
        input.start,
        input.len,
        descriptor(&c.g.input)?,
        outs.len().try_into()?,
        ops.len().try_into()?,
        c.weights.len().try_into()?,
        2 | u32::from(chip == "p4")
            | if typed { nomi::qgraph::TYPED_IO } else { 0 }
            | if stateful { nomi::qgraph::STATEFUL } else { 0 }
            | if streamed {
                nomi::qgraph::STREAM_INPUT
            } else {
                0
            },
    ] {
        blob.extend(v.to_le_bytes());
    }
    for name in &outs {
        let s = c.spans[name];
        for v in [s.start, s.len, descriptor(name)?] {
            blob.extend(v.to_le_bytes());
        }
    }
    blob.extend(&ops);
    blob.resize(blob.len().next_multiple_of(16), 0);
    blob.extend(&c.weights);
    eprintln!(
        "{chip}: {} operations before fusion; {} bytes plan, {} bytes parameters, {peak} bytes activation arena",
        imported_nodes,
        ops.len(),
        c.weights.len()
    );
    if extended {
        eprintln!(
            "Target firmware requires CONFIG_NOMI_ESPDL_TRANSFORMER=y (Rust feature espdl-transformer)"
        );
    }
    if let Some((path, report)) = report {
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(blob)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_can_pack_only_private_attention_values() {
        use reader::{Attr, Value};
        let run = |exposed: bool, dtype, width| {
            let ty = if dtype == 5 { "S16" } else { "S8" };
            let quant = || ("quant_type".into(), Attr::Text(ty.into()));
            let transpose = |y: &str| Node {
                name: y.into(),
                op: "Transpose".into(),
                ins: vec!["x".into()],
                outs: vec![y.into()],
                attrs: HashMap::from([quant(), ("perm".into(), Attr::Ints(vec![0, 2, 1, 3]))]),
            };
            let mut outputs = vec!["out".into()];
            if exposed {
                outputs.push("v".into());
            }
            let graph = Graph {
                nodes: vec![
                    transpose("q"),
                    transpose("v"),
                    Node {
                        name: "attention".into(),
                        op: "Attention".into(),
                        ins: vec!["q".into(), "q".into(), "v".into()],
                        outs: vec!["out".into()],
                        attrs: HashMap::from([quant()]),
                    },
                ],
                input: "x".into(),
                outputs,
                constants: HashMap::new(),
                vals: ["x", "q", "v", "out"]
                    .map(|name| {
                        let dims = if name == "x" {
                            vec![1, 65, 3, width]
                        } else {
                            vec![1, 3, 65, width]
                        };
                        (
                            name.to_owned(),
                            Value {
                                dtype,
                                exp: -6,
                                dims,
                            },
                        )
                    })
                    .into(),
            };
            let bytes = compile_graph(graph, "p4", PlanMode::Full, None).unwrap();
            let model = nomi::qgraph::Model::load(&bytes).unwrap();
            assert_eq!(
                model
                    .operations()
                    .any(|op| matches!(op, Ok(Op::BlockedAttention(_)))),
                !exposed
            );
            let mut arena = vec![0; model.arena_bytes()];
            for (i, x) in model.input_mut(&mut arena).unwrap().iter_mut().enumerate() {
                *x = (i * 37 + i / 11) as i8;
            }
            model.run(&mut arena).unwrap();
            let (out, _) = model.output(0).unwrap();
            arena[out.start as usize..][..out.len as usize].to_vec()
        };
        for (dtype, width) in [(3, 64), (5, 24)] {
            assert_eq!(run(true, dtype, width), run(false, dtype, width));
        }
    }

    #[test]
    fn small_plan_shares_equal_casts_but_keeps_distinct_or_observable_results() {
        use reader::{Tensor, Value};
        let node = |op: &str, x: &str, scale: &str, out: &str| Node {
            name: out.into(),
            op: op.into(),
            ins: vec![x.into(), scale.into()],
            outs: vec![out.into()],
            attrs: HashMap::new(),
        };
        let value = |dtype, exp| Value {
            dims: vec![16],
            dtype,
            exp,
        };
        let constant = |raw: &'static [u8]| Tensor {
            dims: vec![1],
            dtype: 3,
            exp: vec![0],
            raw,
        };
        let mut g = Graph {
            nodes: vec![
                node("RequantizeLinear", "x", "s", "a"),
                node("RequantizeLinear", "x", "dup", "b"),
                node("RequantizeLinear", "x", "s", "c"),
                node("RequantizeLinear", "x", "other", "d"),
                node("ReduceMean", "a", "axes", "m"),
                node("ReduceMean", "b", "axes", "n"),
                node("Sub", "c", "b", "z"),
                node("RequantizeLinear", "x", "s", "e"),
                node("RequantizeLinear", "x", "s", "out"),
            ],
            vals: HashMap::from([
                ("x".into(), value(3, -1)),
                ("a".into(), value(5, -8)),
                ("b".into(), value(5, -8)),
                ("c".into(), value(5, -9)),
                ("d".into(), value(5, -8)),
                ("e".into(), value(5, -8)),
                ("out".into(), value(5, -8)),
            ]),
            constants: HashMap::from([
                ("s".into(), constant(&[1])),
                ("dup".into(), constant(&[1])),
                ("other".into(), constant(&[2])),
                ("axes".into(), constant(&[0])),
            ]),
            input: "x".into(),
            outputs: vec!["out".into()],
        };
        normalize::schedule_widening(&mut g);
        let names: Vec<_> = g.nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["a", "m", "n", "c", "d", "z", "e", "out"]);
        assert_eq!(g.nodes[2].ins[0], "a");
        assert_eq!(g.nodes[5].ins, ["c", "a"]);
    }

    #[test]
    fn fusion_crosses_an_independent_branch_and_keeps_observable_intermediates() {
        let node = |op: &str, x: &str, y: &str| Node {
            name: y.into(),
            op: op.into(),
            ins: vec![x.into()],
            outs: vec![y.into()],
            attrs: HashMap::new(),
        };
        let mut g = Graph {
            nodes: vec![
                node("Conv", "input", "a"),
                node("Conv", "input", "b"),
                node("Swish", "a", "c"),
                node("Swish", "b", "d"),
            ],
            vals: HashMap::new(),
            constants: HashMap::new(),
            input: "input".into(),
            outputs: vec!["b".into(), "c".into(), "d".into()],
        };
        let plan = steps(&g);
        assert_eq!(plan.len(), 3);
        assert_eq!(plan[0].outputs(), &["c"]);
        assert_eq!(plan[1].outputs(), &["b"]);
        assert_eq!(plan[2].outputs(), &["d"]);
        g.nodes.push(node("Swish", "a", "e"));
        assert_eq!(steps(&g).len(), 5);
    }
}
