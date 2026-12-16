//! Lower mixed-width tensors to byte-addressed plans with prepacked constants.
use super::{Compiler, Node, elems, geometry};
use anyhow::{Context, Result, bail, ensure};
use nomi::graph::Span;
use nomi::qgraph::{
    Lookup, Op,
    wide::{Binary, Operand, WideOp},
};

/// A valid dilated 1D convolution is a pointwise projection over overlapping
/// read-only views. Each view advances by one frame per output. Treat frames
/// as rows so the ordinary dual-core split can divide a single sequence.
fn temporal_views(
    src: Span,
    channels: usize,
    width: usize,
    dilation: usize,
) -> Option<([Span; 4], [u32; 4], u32)> {
    if !(2..=4).contains(&width) || dilation == 0 || channels == 0 {
        return None;
    }
    let channels = u32::try_from(channels).ok()?;
    let step = u32::try_from(dilation).ok()?.checked_mul(channels)?;
    let len = src.len.checked_sub(step.checked_mul(width as u32 - 1)?)?;
    if len == 0 || !len.is_multiple_of(channels) {
        return None;
    }
    let mut sources = [Span { start: 0, len: 0 }; 4];
    let mut sizes = [0; 4];
    for i in 0..width {
        sources[i] = Span {
            start: src.start.checked_add(step * i as u32)?,
            len,
        };
        sizes[i] = channels;
    }
    Some((sources, sizes, len / channels))
}

impl Compiler<'_> {
    pub(super) fn wide_op(&mut self, n: &Node) -> Result<Option<Op>> {
        let x = &n.ins[0];
        let y = &n.outs[0];
        let a16 = self.g.vals[x].dtype == 5;
        let b16 = self.g.vals[y].dtype == 5;
        if !a16 && !b16 && !matches!(n.op.as_str(), "DilatedConv" | "StreamingCache") {
            return Ok(None);
        }
        if matches!(
            n.op.as_str(),
            "Reshape"
                | "Flatten"
                | "Squeeze"
                | "Unsqueeze"
                | "Transpose"
                | "Concat"
                | "Slice"
                | "Split"
                | "FrameTail"
                | "SpatialPad"
        ) {
            return Ok(None);
        }
        let src = self.spans[x];
        let dst = self.spans[y];
        let shape = &self.shapes[x];
        let channels = *shape.last().context("empty input")?;
        let hwc = match shape.as_slice() {
            [1, h, w, c] => [*h, *w, *c],
            [1, w, c] => [1, *w, *c],
            _ => [1, elems(shape)? / channels, channels],
        };
        let op = match n.op.as_str() {
            "StreamingCache" => WideOp::StreamingCache { src, dst },
            "RequantizeLinear" => WideOp::Requant {
                src,
                dst,
                input16: a16,
                output16: b16,
                shift: (self.exp(y)? - self.exp(x)?).try_into()?,
            },
            "LUT" | "Sqrt" => {
                let table = self
                    .g
                    .constants
                    .get(n.text("lut")?)
                    .context("undefined 16-bit lookup table")?;
                ensure!(a16 && b16 && table.dtype == 5 && table.raw.len() >= 4);
                let intervals = table.raw.len() / 2 - 1;
                ensure!(intervals.is_power_of_two() && intervals <= 65536);
                WideOp::Lookup {
                    src,
                    dst,
                    table: self.store(table.raw, 2)?,
                }
            }
            "FrameMean" => {
                ensure!(!a16 && b16 && shape.len() == 3 && shape[0] == 1);
                let exponent = i32::try_from(n.int("input_exp")?)?;
                let factor = (1. / hwc[1] as f32) * 2f32.powi(exponent - self.exp(y)?);
                let square = if let Some(center) = n.ins.get(1) {
                    Some((self.spans[center], u8::try_from(n.int("square_shift")?)?))
                } else {
                    None
                };
                WideOp::FrameMean {
                    src,
                    dst,
                    factor,
                    widen: n.int("widen")?.try_into()?,
                    square,
                }
            }
            "ReduceMean" | "AveragePool" => {
                ensure!(a16 && b16);
                let (k, s) = if n.op == "ReduceMean" {
                    ([hwc[0], hwc[1]], [1, 1])
                } else {
                    let (k, s, p) = geometry(n)?;
                    ensure!(p == [0, 0]);
                    (k, s)
                };
                let factor = (1. / elems(&k)? as f32) * 2f32.powi(self.exp(x)? - self.exp(y)?);
                WideOp::Average {
                    src,
                    dst,
                    hwc: hwc.map(|v| v as u32),
                    kernel: k.map(|v| v as u32),
                    stride: s.map(|v| v as u32),
                    factor,
                }
            }
            "Add" | "Sub" | "Mul" | "Div" => {
                let b = &n.ins[1];
                let e0 = self.exp(x)?;
                let e1 = self.exp(b)?;
                let ey = self.exp(y)?;
                ensure!(a16 && b16);
                let (kind, exp) = match n.op.as_str() {
                    "Add" => (Binary::Add, 0),
                    "Sub" => (Binary::Sub, 0),
                    "Mul" => (Binary::Mul, e0 + e1 - ey),
                    _ => (Binary::Div, e0 - e1 - ey),
                };
                let right = if let Some(t) = self.g.constants.get(b) {
                    ensure!(t.dtype == 5);
                    Operand::Constant(self.store(t.raw, 2)?)
                } else {
                    ensure!(self.g.vals[b].dtype == 5);
                    Operand::Tensor(self.spans[b])
                };
                WideOp::Binary {
                    left: src,
                    right,
                    dst,
                    kind,
                    factor: 2f32.powi(exp),
                }
            }
            "Conv" | "Gemm" | "DilatedConv" => {
                ensure!(a16 == b16 && matches!(n.ins.len(), 2 | 3));
                let gemm = n.op == "Gemm";
                let (k, s, p) = if gemm {
                    ([1, 1], [1, 1], [0, 0])
                } else {
                    geometry(n)?
                };
                let dilation = if n.op == "DilatedConv" {
                    usize::try_from(n.ints("dilations")?[1])?
                } else {
                    1
                };
                let groups = if gemm { 1 } else { n.int("group")?.try_into()? };
                let oc = *self.shapes[y].last().context("filter count")?;
                ensure!(groups == 1 || (groups == channels && oc == channels));
                let t = &self.g.constants[&n.ins[1]];
                let w8 = t.dtype == 3;
                ensure!(w8 || (t.dtype == 5 && a16));
                let ww = if w8 { 1 } else { 2 };
                let taps = elems(&[k[0], k[1], channels / groups])?;
                ensure!(
                    t.dims
                        == if groups == 1 {
                            vec![k[0], k[1], channels, oc]
                        } else {
                            vec![k[0], k[1], oc, 1]
                        }
                );
                ensure!(t.exp.len() == 1 || t.exp.len() == oc);
                ensure!(t.raw.len() == elems(&[taps, oc, ww])?);
                let bias = n
                    .ins
                    .get(2)
                    .map(|k| self.g.constants.get(k).context("constant bias"))
                    .transpose()?;
                if let Some(b) = bias {
                    ensure!(
                        b.dims == [oc]
                            && (b.exp.len() == 1 || b.exp.len() == oc)
                            && b.dtype == if a16 { 7 } else { 6 }
                    );
                }
                let mut shifts = Vec::with_capacity(oc);
                let mut biases = Vec::with_capacity(8 * oc);
                for ch in 0..oc {
                    let e = self.exp(x)? + t.exp[ch % t.exp.len()];
                    shifts.push(i8::try_from(self.exp(y)? - e)? as u8);
                    let v = if let Some(b) = bias {
                        ensure!(b.exp[ch % b.exp.len()] == e);
                        if a16 {
                            i64::from_le_bytes(b.raw[8 * ch..][..8].try_into()?)
                        } else {
                            i64::from(i32::from_le_bytes(b.raw[4 * ch..][..4].try_into()?))
                        }
                    } else {
                        0
                    };
                    biases.extend(v.to_le_bytes());
                }
                let relu = match n.text("activation")? {
                    "Linear" => false,
                    "Relu" => true,
                    v => bail!("unsupported activation {v}"),
                };
                // Only reduce in i32 when every intermediate is bounded,
                // including bias. Depthwise and dense filters both keep
                // complete INT8 blocks in tap-major order.
                if !a16
                    && w8
                    && hwc[0] == 1
                    && k[0] == 1
                    && p == [0, 0]
                    && s == [1, 1]
                    && channels.is_multiple_of(16)
                    && oc.is_multiple_of(16)
                    && shifts.iter().all(|&v| v <= 31)
                    && biases.chunks_exact(8).all(|v| {
                        let b = i64::from_le_bytes(v.try_into().unwrap());
                        taps as i64 <= (i64::from(i32::MAX) - b.abs()) / 16384
                    })
                {
                    let compact = || {
                        biases
                            .chunks_exact(8)
                            .flat_map(|v| v[..4].iter().copied())
                            .collect::<Vec<_>>()
                    };
                    let extent = (k[1] - 1)
                        .checked_mul(dilation)
                        .and_then(|v| v.checked_add(1))
                        .context("dilated kernel")?;
                    if groups == channels && (hwc[1].is_multiple_of(dilation) || extent <= 9) {
                        let (height, width, kernel, weights) = if hwc[1].is_multiple_of(dilation) {
                            // A strip of adjacent frames forms one image row.
                            // Walking vertically reads one in every d frames.
                            (
                                hwc[1] / dilation,
                                dilation,
                                [k[1], 1],
                                self.store(t.raw, 16)?,
                            )
                        } else {
                            // A partial last row cannot be reinterpreted. Insert
                            // zero taps in the small filter, not in every frame.
                            let mut filter = vec![0; elems(&[oc, extent])?];
                            for (i, block) in t.raw.chunks_exact(16).enumerate() {
                                let offset = ((i / k[1]) * extent + (i % k[1]) * dilation) * 16;
                                filter[offset..][..16].copy_from_slice(block);
                            }
                            (1, hwc[1], [1, extent], self.store(&filter, 16)?)
                        };
                        return Ok(Some(Op::Conv {
                            src,
                            dst,
                            weights,
                            bias: self.store(&compact(), 4)?,
                            shifts: self.store(&shifts, 1)?,
                            hwc: [height.try_into()?, width.try_into()?, channels.try_into()?],
                            kernel: kernel.map(|v| v as u32),
                            pad: [0, 0],
                            stride: [1, 1],
                            groups: groups.try_into()?,
                            lut: relu.then_some(Lookup::RELU),
                        }));
                    }
                    if groups == 1
                        && let Some((sources, sizes, frames)) =
                            temporal_views(src, channels, k[1], dilation)
                    {
                        ensure!(elems(&[frames as usize, oc])? == dst.len as usize);
                        return Ok(Some(Op::JoinedPointwise {
                            sources,
                            channels: sizes,
                            upsample: 0,
                            spatial: [frames, 1],
                            dst,
                            weights: self.store(t.raw, 16)?,
                            bias: self.store(&compact(), 4)?,
                            shifts: self.store(&shifts, 1)?,
                            lut: relu.then_some(Lookup::RELU),
                        }));
                    }
                }
                // Preserve the export's eight-output order when PIE can feed
                // an entire input window to its signed halfword accumulators.
                let rgb = channels == 3
                    && k == [3, 3]
                    && !w8
                    && self.rounding == nomi::quant::Rounding::HalfEven;
                let packed = a16
                    && groups == 1
                    && dilation == 1
                    && (rgb || channels.is_multiple_of(4 * ww))
                    // P4 pointwise layers can write on a word pitch. Keep
                    // the exported channel-major tail for a final short block.
                    && (oc.is_multiple_of(8)
                        || (self.rounding == nomi::quant::Rounding::HalfEven
                            && k == [1, 1]
                            && oc > 8
                            && oc.is_multiple_of(2)))
                    && shifts.iter().all(|&s| s <= 31)
                    && (self.rounding == nomi::quant::Rounding::HalfEven
                        || (!w8
                            && shifts.chunks_exact(8).all(|g| g.iter().all(|&n| n == g[0]))
                            && nomi::qgraph::wide::fits_40bit_projection(t.raw, &biases)));
                if packed && !w8 && k == [3, 3] && p == [1, 1] && matches!(s, [1, 1] | [2, 2]) {
                    let filter = if rgb {
                        // Gathered RGB windows have 27 samples and five
                        // zeros. Pad the filters once, outside inference.
                        let mut padded = vec![0; elems(&[oc, 32, 2])?];
                        for (source, slot) in t
                            .raw
                            .chunks_exact(27 * 16)
                            .zip(padded.chunks_exact_mut(32 * 16))
                        {
                            slot[..source.len()].copy_from_slice(source);
                        }
                        self.store(&padded, 16)?
                    } else {
                        self.store(t.raw, 16)?
                    };
                    return Ok(Some(Op::Wide(WideOp::PackedConv3x3 {
                        src,
                        dst,
                        filter,
                        bias: self.store(&biases, 8)?,
                        shifts: self.store(&shifts, 1)?,
                        hwc: hwc.map(|v| v as u32),
                        stride: s[0] as u32,
                        relu,
                    })));
                }
                if packed && k[0] == 1 && (k[1] == 1 || hwc[0] == 1) && s == [1, 1] && p == [0, 0] {
                    let filter = self.store(t.raw, 16)?;
                    let bias = self.store(&biases, 8)?;
                    let shifts = self.store(&shifts, 1)?;
                    let hwc = hwc.map(|v| v as u32);
                    let kernel = k.map(|v| v as u32);
                    let op = if w8 {
                        WideOp::PackedConvW8 {
                            src,
                            dst,
                            filter,
                            bias,
                            shifts,
                            hwc,
                            kernel,
                            relu,
                        }
                    } else {
                        WideOp::PackedConv {
                            src,
                            dst,
                            filter,
                            bias,
                            shifts,
                            hwc,
                            kernel,
                            relu,
                        }
                    };
                    return Ok(Some(Op::Wide(op)));
                }
                let lane = if a16 { 8 } else { 16 };
                let mut filter = vec![0; t.raw.len()];
                // Complete output blocks are tap-major. The dense tail stores
                // each output filter contiguously in the exported model.
                for ch in 0..oc {
                    let base = ch / lane * lane;
                    let local = ch - base;
                    let lanes = (oc - base).min(lane);
                    for tap in 0..taps {
                        let pos = base * taps
                            + if groups == 1 && lanes < lane {
                                local * taps + tap
                            } else {
                                tap * lanes + local
                            };
                        filter[(ch * taps + tap) * ww..][..ww]
                            .copy_from_slice(&t.raw[pos * ww..][..ww]);
                    }
                }
                WideOp::Conv {
                    src,
                    dst,
                    filter: self.store(&filter, 16)?,
                    bias: self.store(&biases, 8)?,
                    shifts: self.store(&shifts, 1)?,
                    hwc: hwc.map(|n| n as u32),
                    kernel: k.map(|v| v as u32),
                    stride: s.map(|v| v as u32),
                    pad: p.map(|v| v as u32),
                    groups: groups.try_into()?,
                    relu,
                    weight8: w8,
                    activation8: !a16,
                    dilation: dilation.try_into()?,
                }
            }
            op => bail!("unsupported mixed-width {op}"),
        };
        Ok(Some(Op::Wide(op)))
    }
}

#[test]
fn temporal_views_share_only_input_bytes_and_respect_dilation() {
    let src = Span {
        start: 96,
        len: 11 * 16,
    };
    let (spans, channels, frames) = temporal_views(src, 16, 3, 2).unwrap();
    assert_eq!(frames, 7);
    assert_eq!(channels, [16, 16, 16, 0]);
    assert_eq!(spans.map(|s| s.start), [96, 128, 160, 0]);
    assert_eq!(spans.map(|s| s.len), [112, 112, 112, 0]);
    assert!(temporal_views(src, 16, 3, 6).is_none());
    assert!(temporal_views(src, 16, 5, 1).is_none());
    assert!(temporal_views(src, 16, 3, usize::MAX).is_none());
    assert!(
        temporal_views(
            Span {
                start: u32::MAX - 16,
                ..src
            },
            16,
            3,
            1
        )
        .is_none()
    );
    assert!(
        temporal_views(
            Span {
                len: src.len - 1,
                ..src
            },
            16,
            3,
            2
        )
        .is_none()
    );
    assert!(temporal_views(src, 16, 3, 0).is_none());
    assert!(temporal_views(src, 0, 3, 1).is_none());
}
