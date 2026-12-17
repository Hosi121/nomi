//! Keep small feature maps and rebuild only the required rows of large
//! intermediates. Every multiply, activation and rounding boundary remains
//! an ordinary operation in the packed graph. An optional reader supplies
//! only the input rows required by each band.

use super::{Compiler, Node};
use crate::arena::{self, Lifetime};
use anyhow::{Context, Result, ensure};
use nomi::graph::Span;
use nomi::qgraph::{
    Op,
    tensor::TensorOp,
    wide::{Operand, WideOp},
};
use std::collections::HashMap;

mod attention;
mod sections;
use sections::Sections;

#[cfg(test)]
mod tests;

// Half-open row coordinates in the original tensor, even on a cropped buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rows {
    lo: u32,
    hi: u32,
}

impl Rows {
    fn len(self) -> u32 {
        self.hi - self.lo
    }

    fn union(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis {
    Whole,
    Same,
    Pad {
        input: u32,
        top: u32,
    },
    Window {
        input: u32,
        kernel: u32,
        stride: u32,
        pad: u32,
    },
    FixedPad3 {
        input: u32,
        stride: u32,
    },
    Enlarge(u32),
    Repeat(u32),
    Subpixel,
    Joined2x(u8),
    ScaleChannels,
}

impl Axis {
    // Most operators read the same row range from every input. A joined
    // projection can read half as many rows from selected sources. A
    // channel multiplier always reads its complete one-row period.
    fn operand(self, index: usize, rows: Rows) -> Rows {
        match self {
            Self::Joined2x(mask) if mask & (1 << index) != 0 => Rows {
                lo: rows.lo / 2,
                hi: rows.hi / 2,
            },
            Self::ScaleChannels if index == 1 => Rows { lo: 0, hi: 1 },
            _ => rows,
        }
    }

    // Interior convolutions consume the halo with zero vertical padding.
    // At either image edge keep symmetric padding and discard excess rows.
    fn window(self, y: Rows, height: u32) -> (Rows, Rows) {
        match self {
            Self::Same | Self::ScaleChannels => (y, y),
            Self::Joined2x(_) => {
                // The low-resolution operand repeats on even row pairs.
                // Expand both ends before deriving the individual views.
                let (_, pair) = Self::Repeat(2).window(y, height);
                (pair, pair)
            }
            Self::Pad { input, top } => {
                // A band wholly in the padding still copies one real row.
                // This keeps the ordinary Fill + Copy pair nonempty and
                // gives the next operation a view of just the requested rows.
                let x = Rows {
                    lo: y.lo.saturating_sub(top).min(input - 1),
                    hi: y.hi.saturating_sub(top).clamp(1, input),
                };
                (
                    x,
                    y.union(Rows {
                        lo: top + x.lo,
                        hi: top + x.hi,
                    }),
                )
            }
            Self::Window {
                input,
                kernel,
                stride,
                pad,
            } => {
                // Coordinates before removing the padding. Axis construction
                // verified that input + 2*pad, and hence both ends, fit.
                let first = y.lo * stride;
                let end = (y.hi - 1) * stride + kernel - pad;
                if first >= pad && end <= input {
                    return (
                        Rows {
                            lo: first - pad,
                            hi: end,
                        },
                        y,
                    );
                }
                // Align the origin to the global stride when either true
                // image edge is in the band. Discard extra output at the
                // interior edge, where the local padding is artificial.
                let lo = first.saturating_sub(pad) / stride;
                let rows = Rows {
                    lo: lo * stride,
                    hi: end.min(input),
                };
                let hi = lo + (rows.len() + 2 * pad - kernel) / stride + 1;
                (rows, Rows { lo, hi })
            }
            Self::FixedPad3 { input, stride } => {
                // Packed 3x3 INT16 has an implicit one-pixel border on
                // every call. Keep one preceding output to consume it.
                let origin = y.lo.saturating_sub(1);
                let x = Rows {
                    lo: origin * stride,
                    hi: ((y.hi - 1) * stride).saturating_add(2).min(input),
                };
                (
                    x,
                    Rows {
                        lo: origin,
                        hi: origin + x.len().div_ceil(stride),
                    },
                )
            }
            Self::Enlarge(k) => {
                // Each half-pixel phase sees at most one additional input
                // row on either side. A power of two preserves FP32 phases.
                let x = Rows {
                    lo: (y.lo / k).saturating_sub(1),
                    hi: (y.hi.div_ceil(k) + 1).min(height / k),
                };
                (
                    x,
                    Rows {
                        lo: x.lo * k,
                        hi: x.hi * k,
                    },
                )
            }
            Self::Subpixel => Self::Repeat(2).window(y, height),
            Self::Repeat(k) => {
                let x = Rows {
                    lo: y.lo / k,
                    hi: y.hi.div_ceil(k),
                };
                (
                    x,
                    Rows {
                        lo: x.lo * k,
                        hi: x.hi * k,
                    },
                )
            }
            Self::Whole => unreachable!("materialized barrier"),
        }
    }
}

// Only activation spans are relinked. Parameters stay in the original bank.
fn fields(op: &mut Op) -> Option<(Vec<&mut Span>, &mut Span)> {
    match op {
        Op::Conv { src, dst, .. }
        | Op::AlignedConv { src, dst, .. }
        | Op::Pool { src, dst, .. }
        | Op::GlobalAverage { src, dst, .. }
        | Op::AveragePool { src, dst, .. }
        | Op::AddConstant { src, dst, .. }
        | Op::PRelu { src, dst, .. }
        | Op::Softmax { src, dst, .. }
        | Op::Upsample2x { src, dst, .. }
        | Op::UpsampleNearest { src, dst, .. }
        | Op::Copy { src, dst, .. }
        | Op::PadCopy { src, dst, .. }
        | Op::Lut { src, dst, .. }
        | Op::Wide(
            WideOp::Requant { src, dst, .. }
            | WideOp::Lookup { src, dst, .. }
            | WideOp::Conv { src, dst, .. }
            | WideOp::PackedConv { src, dst, .. }
            | WideOp::PackedConv3x3 { src, dst, .. }
            | WideOp::PackedConvW8 { src, dst, .. }
            | WideOp::Binary {
                left: src,
                right: Operand::Constant(_),
                dst,
                ..
            }
            | WideOp::Average { src, dst, .. },
        )
        | Op::Tensor(TensorOp::Bilinear { src, dst, .. }) => Some((vec![src], dst)),
        Op::JoinedPointwise { sources, dst, .. } => {
            Some((sources.iter_mut().take_while(|s| s.len != 0).collect(), dst))
        }
        Op::Add { left, right, dst }
        | Op::MatMul {
            left, right, dst, ..
        }
        | Op::Wide(WideOp::Interleave {
            left, right, dst, ..
        })
        | Op::Wide(WideOp::Binary {
            left,
            right: Operand::Tensor(right),
            dst,
            ..
        })
        | Op::Mul {
            left, right, dst, ..
        } => Some((vec![left, right], dst)),
        Op::Fill { dst, .. } | Op::ReadInput { dst, .. } => Some((vec![], dst)),
        _ => None,
    }
}

struct Map {
    name: String,
    height: u32,
    pitch: u32,
    ops: Vec<Op>,
    // Indices in field order, including every source of a concatenation.
    inputs: Vec<usize>,
    axis: Axis,
}

// Concat and Split lower to channel copies. Cut the dense pixel dimension
// only when each transfer stays within one source and destination pixel.
fn channel_copy(op: &Op, height: u32) -> bool {
    let Op::Copy {
        src,
        dst,
        dims: [1, 1, 1, pixels, channels],
        read: [0, 0, 0, input, 1],
        write: [0, 0, 0, output, 1],
        from,
        to,
    } = op
    else {
        return false;
    };
    from.checked_add(*channels).is_some_and(|end| end <= *input)
        && pixels.is_multiple_of(height)
        && pixels.checked_mul(*input) == Some(src.len)
        && pixels.checked_mul(*output) == Some(dst.len)
        && to.checked_add(*channels).is_some_and(|end| end <= *output)
}

impl Map {
    fn len(&self) -> u32 {
        self.height * self.pitch
    }

    fn operand_axis(&self, maps: &[Self]) -> Option<Axis> {
        match self.ops.as_slice() {
            [
                Op::JoinedPointwise {
                    upsample, spatial, ..
                },
            ] if *upsample != 0
                && spatial[0] == self.height
                && self.height.is_multiple_of(2)
                && self.inputs.iter().enumerate().all(|(i, &v)| {
                    let repeat = upsample & (1 << i) != 0;
                    maps[v].height == self.height / if repeat { 2 } else { 1 }
                }) =>
            {
                Some(Axis::Joined2x(*upsample))
            }
            [Op::Mul { left, right, .. }]
                if left.len == self.len()
                    && right.len != 0
                    && self.pitch.is_multiple_of(right.len)
                    && maps[self.inputs[0]].height == self.height
                    && maps[self.inputs[1]].height == 1 =>
            {
                Some(Axis::ScaleChannels)
            }
            _ => None,
        }
    }

    // insert_zeros::project_rows emits one 1x1 operation per output
    // row. Consecutive pairs read the same input with different filters.
    fn subpixel_rows(&self, ops: &[Op], input: &Map, src: Span, dst: Span) -> bool {
        input.height.checked_mul(2) == Some(self.height)
            && ops.len() == self.height as usize
            && ops.iter().enumerate().all(|(i, op)| {
                let (Op::Conv {
                    src: read,
                    dst: write,
                    hwc: [1, ..],
                    kernel: [1, 1],
                    ..
                }
                | Op::AlignedConv {
                    src: read,
                    dst: write,
                    hwc: [1, ..],
                    kernel: [1, 1],
                    ..
                }) = op
                else {
                    return false;
                };
                let y = i as u32;
                read.len == input.pitch
                    && read.start == src.start + (y / 2) * input.pitch
                    && write.len == self.pitch
                    && write.start == dst.start + y * self.pitch
            })
    }

    fn axis(&self, maps: &[Self]) -> Axis {
        let h = self.height;
        let inputs_have = |height| self.inputs.iter().all(|&v| maps[v].height == height);
        let same = inputs_have(h);
        match self.ops.as_slice() {
            [
                Op::Conv {
                    hwc,
                    stride,
                    kernel,
                    pad,
                    ..
                }
                | Op::AlignedConv {
                    hwc,
                    stride,
                    kernel,
                    pad,
                    ..
                }
                | Op::Pool {
                    hwc,
                    stride,
                    kernel,
                    pad,
                    ..
                }
                | Op::Wide(WideOp::Conv {
                    hwc,
                    stride,
                    kernel,
                    pad,
                    ..
                }),
            ] if inputs_have(hwc[0]) => {
                let (input, stride, kernel, pad) = (hwc[0], stride[0], kernel[0], pad[0]);
                let extent = pad
                    .checked_mul(2)
                    .and_then(|p| input.checked_add(p))
                    .and_then(|n| n.checked_sub(kernel));
                if pad < kernel && stride != 0 && extent.is_some_and(|n| n / stride == h - 1) {
                    Axis::Window {
                        input,
                        stride,
                        kernel,
                        pad,
                    }
                } else {
                    Axis::Whole
                }
            }
            [
                Op::Add { .. }
                | Op::Lut { .. }
                | Op::JoinedPointwise { upsample: 0, .. }
                | Op::Wide(
                    WideOp::Interleave { .. } | WideOp::Lookup { .. } | WideOp::Requant { .. },
                ),
            ] if same => Axis::Same,
            [
                Op::Wide(
                    WideOp::PackedConv {
                        hwc,
                        kernel: [1, _],
                        ..
                    }
                    | WideOp::PackedConvW8 {
                        hwc,
                        kernel: [1, _],
                        ..
                    },
                ),
            ] if same && hwc[0] == h => Axis::Same,
            [Op::Wide(WideOp::PackedConv3x3 { hwc, stride, .. })]
                if inputs_have(hwc[0])
                    && matches!(stride, 1 | 2)
                    && hwc[0].div_ceil(*stride) == h =>
            {
                Axis::FixedPad3 {
                    input: hwc[0],
                    stride: *stride,
                }
            }
            // A constant table repeats from index zero at the start of
            // each cropped call. Only cut on a complete period.
            [
                Op::PRelu { alpha: values, .. }
                | Op::AddConstant { values, .. }
                | Op::Wide(WideOp::Binary {
                    right: Operand::Constant(values),
                    ..
                }),
            ] if same && values.len != 0 && self.pitch.is_multiple_of(values.len) => Axis::Same,
            [
                Op::Wide(WideOp::Binary {
                    left,
                    right: Operand::Tensor(right),
                    ..
                }),
            ] if same && left.len == right.len => Axis::Same,
            [Op::Softmax { width, .. }]
                if same && *width != 0 && self.pitch.is_multiple_of(*width) =>
            {
                Axis::Same
            }
            // Batched attention uses a complete matrix per head. MatMul
            // derives its batch count from the lengths of the three spans.
            [Op::MatMul { m, k, n, .. }]
                if same
                    && h > 1
                    && m.checked_mul(*k) == Some(maps[self.inputs[0]].pitch)
                    && k.checked_mul(*n) == Some(maps[self.inputs[1]].pitch)
                    && m.checked_mul(*n) == Some(self.pitch) =>
            {
                Axis::Same
            }
            [
                Op::Copy {
                    dims: [1, heads, panels, cols, 16],
                    read: [_, input, panel, 1, stride],
                    write: [_, output, step, 16, 1],
                    from: 0,
                    to: 0,
                    ..
                },
            ] if same
                && h > 1
                && *heads == h
                && cols == stride
                && cols.checked_mul(16) == Some(*panel)
                && panel == step
                && panels.checked_mul(*panel) == Some(self.pitch)
                && *input == self.pitch
                && *output == self.pitch
                && maps[self.inputs[0]].pitch == self.pitch =>
            {
                Axis::Same
            }
            [Op::Mul { left, right, .. }] if same && left.len == right.len => Axis::Same,
            [Op::Upsample2x { hwc, .. }]
                if inputs_have(hwc[0]) && hwc[0].checked_mul(2) == Some(h) =>
            {
                Axis::Repeat(2)
            }
            [Op::UpsampleNearest { hwc, factor, .. }]
                if inputs_have(hwc[0]) && hwc[0].checked_mul(u32::from(*factor)) == Some(h) =>
            {
                Axis::Repeat(u32::from(*factor))
            }
            [
                Op::Fill { .. },
                Op::Copy {
                    dims: [1, 1, input, width, channels],
                    read: [0, _, src_pitch, src_channels, 1],
                    write: [0, _, dst_pitch, dst_channels, 1],
                    from: 0,
                    to,
                    ..
                },
            ] if inputs_have(*input)
                && channels == src_channels
                && channels == dst_channels
                && width.checked_mul(*channels) == Some(*src_pitch)
                && maps[self.inputs[0]].pitch == *src_pitch
                && self.pitch == *dst_pitch
                && *input <= h
                && to / dst_pitch <= h - input
                && (to % dst_pitch)
                    .checked_add(*src_pitch)
                    .is_some_and(|end| end <= *dst_pitch) =>
            {
                Axis::Pad {
                    input: *input,
                    top: to / dst_pitch,
                }
            }
            [Op::Tensor(TensorOp::Bilinear { hwc, output, .. })]
                if inputs_have(hwc[0])
                    && h == output[0]
                    && h <= 1 << 23
                    && h.is_multiple_of(hwc[0])
                    && (h / hwc[0]).is_power_of_two() =>
            {
                Axis::Enlarge(h / hwc[0])
            }
            [Op::Fill { .. }, copy] if same && channel_copy(copy, h) => Axis::Same,
            _ if same && self.ops.iter().all(|op| channel_copy(op, h)) => Axis::Same,
            _ => Axis::Whole,
        }
    }

    fn crop(&self, local: &mut Op, rows: Rows, out: Rows) {
        match local {
            Op::ReadInput { offset, .. } => *offset = out.lo * self.pitch,
            Op::Conv {
                hwc, pad, stride, ..
            }
            | Op::AlignedConv {
                hwc, pad, stride, ..
            }
            | Op::Pool {
                hwc, pad, stride, ..
            }
            | Op::Wide(WideOp::Conv {
                hwc, pad, stride, ..
            }) => {
                hwc[0] = rows.len();
                if rows.lo + pad[0] == out.lo * stride[0] {
                    pad[0] = 0;
                }
            }
            Op::Tensor(TensorOp::Bilinear { hwc, output, .. }) => {
                hwc[0] = rows.len();
                output[0] = out.len();
            }
            Op::JoinedPointwise { spatial, .. } => spatial[0] = rows.len(),
            Op::Upsample2x { hwc, .. }
            | Op::UpsampleNearest { hwc, .. }
            | Op::Wide(
                WideOp::PackedConv { hwc, .. }
                | WideOp::PackedConvW8 { hwc, .. }
                | WideOp::PackedConv3x3 { hwc, .. },
            ) => hwc[0] = rows.len(),
            Op::Copy { dims, to, .. } => {
                if let Axis::Pad { top, .. } = self.axis {
                    dims[2] = rows.len();
                    *to = (rows.lo + top - out.lo) * self.pitch + *to % self.pitch;
                } else if dims[1] > 1 {
                    dims[1] = rows.len();
                } else {
                    dims[3] = dims[3] / self.height * rows.len();
                }
            }
            _ => {}
        }
    }
}

struct Graph {
    maps: Vec<Map>,
    outputs: Vec<usize>,
    split_queries: bool,
}

#[derive(Clone, Copy)]
struct Checkpoint {
    map: usize,
    rows: Rows,
}

// A materialized result may have one part that reads a saved suffix and
// another that rebuilds the same producer. They share the output buffer.
#[derive(Clone, Copy)]
struct Segment {
    root: usize,
    range: Rows,
    step: u32,
    reuse: bool,
}

fn macs(op: &Op, bytes: u32) -> u128 {
    let (elements, channels, [kh, kw]) = match op {
        Op::Conv {
            hwc,
            kernel,
            groups,
            ..
        }
        | Op::AlignedConv {
            hwc,
            kernel,
            groups,
            ..
        } => (bytes, hwc[2] / groups, *kernel),
        Op::Wide(WideOp::Conv {
            hwc,
            kernel,
            groups,
            activation8,
            ..
        }) => {
            let elements = if *activation8 { bytes } else { bytes / 2 };
            (elements, hwc[2] / groups, *kernel)
        }
        Op::Wide(
            WideOp::PackedConv { hwc, kernel, .. } | WideOp::PackedConvW8 { hwc, kernel, .. },
        ) => (bytes / 2, hwc[2], *kernel),
        Op::Wide(WideOp::PackedConv3x3 { hwc, .. }) => (bytes / 2, hwc[2], [3, 3]),
        Op::JoinedPointwise { channels, .. } => {
            return u128::from(bytes) * channels.iter().copied().map(u128::from).sum::<u128>();
        }
        _ => return 0,
    };
    [elements, channels, kh, kw]
        .map(u128::from)
        .into_iter()
        .product()
}

pub(super) struct Plan {
    pub(super) peak: u32,
    pub(super) ops: Vec<u8>,
    pub(super) spans: HashMap<String, Span>,
    pub(super) report: Option<serde_json::Value>,
}

pub(super) fn plan(
    c: &Compiler<'_>,
    schedule: &[(Node, Option<Node>)],
    groups: Vec<Vec<Op>>,
    limit: u32,
    with_report: bool,
    stream: bool,
) -> Result<Option<Plan>> {
    let Some(mut graph) = Graph::new(c, schedule, groups) else {
        return Ok(None);
    };
    if stream {
        // Treat the external input as a zero-argument producer. The same
        // backwards pass that unions convolution halos now determines the
        // byte range to request exactly once per band, even across a fork.
        if graph.outputs.contains(&0) {
            return Ok(None);
        }
        for i in 1..graph.maps.len() {
            let map = &graph.maps[i];
            if map.axis == Axis::Whole && map.inputs.contains(&0) {
                let Some(axis) = map.operand_axis(&graph.maps) else {
                    return Ok(None);
                };
                graph.maps[i].axis = axis;
            }
        }
        graph.maps[0].axis = Axis::Same;
        graph.maps[0].ops.push(Op::ReadInput {
            dst: Span { start: 0, len: 0 },
            offset: 0,
        });
    }
    let Some(Choice {
        program,
        buffers,
        peak,
        layout,
        cache,
        sections,
    }) = graph.choose(limit)?
    else {
        return Ok(None);
    };
    if let Some(cache) = cache {
        let target = &graph.maps[cache.map];
        eprintln!(
            "retaining {}/{} rows of {}",
            cache.rows.len(),
            target.height,
            target.name
        );
    }
    let mut spans = HashMap::new();
    for index in (!stream)
        .then_some(0)
        .into_iter()
        .chain(graph.outputs.iter().copied())
    {
        spans.insert(
            graph.maps[index].name.clone(),
            layout[buffers[index].context("missing input or output")?.id],
        );
    }
    let report = with_report.then(|| {
        if let Some(sections) = sections.or_else(|| stream.then(|| Sections::new(&program))) {
            return sections.report(&program, &layout, peak);
        }
        let bindings: Vec<_> = layout
            .iter()
            .enumerate()
            .map(|(id, &span)| arena::Binding {
                name: &program.names[id],
                owner: id,
                offset: 0,
                span,
                life: program.lives[id],
            })
            .collect();
        arena::report("i8", peak, &bindings)
    });
    eprintln!(
        "rebuilding bands in {} operations, {} convolution MACs including padding",
        program.calls.len(),
        program.macs()
    );
    Ok(Some(Plan {
        peak,
        spans,
        ops: program.encode(&layout)?,
        report,
    }))
}

struct Choice {
    program: Program,
    buffers: Vec<Option<Buffer>>,
    peak: u32,
    layout: Vec<Span>,
    cache: Option<Checkpoint>,
    sections: Option<Sections>,
}

impl Choice {
    fn place_sections(
        program: Program,
        buffers: Vec<Option<Buffer>>,
        limit: u32,
        order: Order,
        best: &mut Option<Self>,
    ) -> bool {
        if best
            .as_ref()
            .is_some_and(|old| old.program.work() <= program.work())
        {
            return false;
        }
        let sections = Sections::new(&program);
        let layout = sections.place(&program, limit).or_else(|| {
            if order == Order::Deferred {
                None
            } else {
                sections.compact(&program, limit)
            }
        });
        let Some((peak, layout)) = layout else {
            return false;
        };
        *best = Some(Self {
            program,
            buffers,
            peak,
            layout,
            cache: None,
            sections: Some(sections),
        });
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Original,
    Deferred,
    Compact,
    OutputsLast,
    SmallOutputsFirst,
}

impl Graph {
    fn choose(&mut self, limit: u32) -> Result<Option<Choice>> {
        if self.outputs.iter().any(|&i| self.maps[i].len() > limit)
            || (self.maps[0].ops.is_empty() && self.maps[0].len() > limit)
        {
            return Ok(None);
        }
        // Keep the established pack whenever it fits. More cuts can
        // otherwise cause expensive prefixes to be evaluated twice.
        if let Some(plan) = self.choose_uniform(limit)? {
            return Ok(Some(plan));
        }
        let mut best = None;
        let mut sliced = self.sliced(limit, 8, true);
        if let Some(index) = self.repeated_conv(&sliced)
            && self.maps[index].len() < limit
        {
            sliced[index] = false;
            self.fit_independent(&sliced, limit, Order::OutputsLast, &mut best)?;
        }
        if best.is_some() {
            return Ok(best);
        }
        let mut joins = false;
        let mut scales = false;
        for i in 1..self.maps.len() {
            if self.maps[i].axis == Axis::Whole
                && let Some(axis) = self.maps[i].operand_axis(&self.maps)
            {
                self.maps[i].axis = axis;
            }
            joins |= matches!(self.maps[i].axis, Axis::Joined2x(_));
            scales |= self.maps[i].axis == Axis::ScaleChannels;
        }
        if (joins || scales)
            && let Some(plan) = self.choose_uniform(limit)?
        {
            return Ok(Some(plan));
        }
        let uses = self.consumer_counts();
        if scales {
            self.keep_reductions(limit, &uses, &mut best)?;
        }
        if joins {
            self.keep_projection(limit, &uses, &mut best)?;
        }
        // Extra panel copies and calls only pay off if no whole-head
        // schedule fits. Reuse the same layout and cost checks.
        if best.is_none()
            && self
                .maps
                .iter()
                .any(|m| m.axis == Axis::Same && matches!(m.ops.as_slice(), [Op::Softmax { .. }]))
        {
            self.split_queries = true;
            if joins {
                self.keep_projection(limit, &uses, &mut best)?;
            }
            if best.is_none() {
                return self.choose_uniform(limit);
            }
        }
        Ok(best)
    }

    fn consumer_counts(&self) -> Vec<usize> {
        let mut uses = vec![0; self.maps.len()];
        for map in &self.maps {
            for &source in &map.inputs {
                uses[source] += 1;
            }
        }
        uses
    }

    fn keep_reductions(&self, limit: u32, uses: &[usize], best: &mut Option<Choice>) -> Result<()> {
        // Collapse each group of gated arms before scheduling the next
        // group. Keep the shared residual projection and its lookup.
        let mut sliced = self.sliced(limit, 8, true);
        for (i, map) in self.maps.iter().enumerate().skip(1) {
            let reduced = matches!(map.ops.as_slice(), [Op::Add { .. }])
                && map
                    .inputs
                    .iter()
                    .any(|&v| self.maps[v].axis == Axis::ScaleChannels);
            let lookup = matches!(map.ops.as_slice(), [Op::Lut { .. }]) && uses[map.inputs[0]] > 1;
            if (map.len() <= limit / 4 && (reduced || uses[i] >= 3))
                || (map.len() <= limit / 3 * 2 && lookup)
            {
                sliced[i] = false;
            }
        }
        self.fit_independent(&sliced, limit, Order::Compact, best)
    }

    fn keep_projection(&self, limit: u32, uses: &[usize], best: &mut Option<Choice>) -> Result<()> {
        // Rebuild the channel splits from one saved projection instead
        // of keeping half a feature map live across a second pyramid.
        let mut sliced = self.cuts(limit, 16, true, true);
        let Some(shared) = self.repeated_conv(&self.sliced(limit, 8, true)) else {
            return Ok(());
        };
        let mut checkpoint = shared;
        for (i, map) in self.maps.iter().enumerate().skip(1) {
            if map.inputs.as_slice() == [shared]
                && uses[i] > 1
                && map.len() <= self.maps[shared].len()
            {
                checkpoint = i;
            }
            if uses[i] >= 3 && map.inputs.len() > 1 && map.len() <= limit / 2 {
                sliced[i] = false;
            }
        }
        sliced[checkpoint] = false;
        self.fit_independent(&sliced, limit, Order::SmallOutputsFirst, best)
    }

    // Slicing all large maps can replay an expensive shared prefix. Raise
    // the threshold in steps, letting smaller maps stay resident when the
    // actual layout permits. Only the host evaluates the alternatives.
    fn choose_uniform(&self, limit: u32) -> Result<Option<Choice>> {
        // Fixed padding makes interior tiles compute extra outputs. Prefer
        // cutting around these filters whenever the whole rows still fit.
        if self
            .maps
            .iter()
            .any(|map| matches!(map.axis, Axis::FixedPad3 { .. }))
            && let Some(plan) = self.choose_bands(limit, false)?
        {
            return Ok(Some(plan));
        }
        if let Some(plan) = self.choose_bands(limit, true)? {
            return Ok(Some(plan));
        }
        self.keep_branches(limit)
    }

    // A shared projection feeding several heads can be cheaper to retain
    // than all the branches needed to rebuild it. Stop replaying the input
    // at the first strided layer smaller than the original image.
    fn keep_branches(&self, limit: u32) -> Result<Option<Choice>> {
        let input = self.maps[0].len();
        let Some(stem) = self.maps.iter().position(|m| {
            matches!(m.axis, Axis::Window { stride, .. } if stride > 1) && m.len() < input
        }) else {
            return Ok(None);
        };
        let uses = self.consumer_counts();
        let mut best = None;
        let mut previous = Vec::new();
        for divisor in [8, 16, 24] {
            let mut sliced = self.sliced(limit, divisor, true);
            let mut retained = false;
            for (i, m) in self.maps.iter().enumerate() {
                if sliced[i] && uses[i] >= 3 && m.inputs.len() > 1 && m.len() <= limit / 3 {
                    sliced[i] = false;
                    retained = true;
                }
            }
            sliced[stem] = false;
            if !retained || previous == sliced {
                continue;
            }
            for order in [Order::Compact, Order::OutputsLast] {
                self.fit_sections(&sliced, limit, order, &mut best)?;
            }
            previous.clone_from(&sliced);
            // A split in the backbone can still replay the same strided
            // convolution for each arm. Keep its result, then re-evaluate
            // fan-out: the projection feeding the split may now be the
            // only repeated filter. Bound the search to those two stages.
            for _ in 0..2 {
                let Some(shared) = self.repeated_conv(&sliced) else {
                    break;
                };
                if self.maps[shared].len() >= limit {
                    break;
                }
                sliced[shared] = false;
                self.fit_sections(&sliced, limit, Order::OutputsLast, &mut best)?;
            }
        }
        Ok(best)
    }

    fn choose_bands(&self, limit: u32, cut_padded: bool) -> Result<Option<Choice>> {
        let mut best: Option<Choice> = None;
        let mut sliced = self.sliced(limit, 8, cut_padded);
        let shared = self.repeated_conv(&sliced);
        for part in [1, 2, 3, 4, 6] {
            if part > 1 {
                let threshold = limit / 8 * part;
                let mut changed = false;
                for (split, map) in sliced.iter_mut().zip(&self.maps).skip(1) {
                    if *split && map.len() <= threshold {
                        *split = false;
                        changed = true;
                    }
                }
                if !changed {
                    continue;
                }
            }
            if !sliced.contains(&true) {
                break;
            }
            if let Some(choice) = self.fit(&sliced, limit)?
                && best
                    .as_ref()
                    .is_none_or(|old| choice.program.work() < old.program.work())
            {
                best = Some(choice);
            }
            // When the input itself is sliced, the first short feature
            // map may be the only useful place to stop replaying the
            // reader and its expansion. Try a later placement of the
            // side branches before discarding this threshold.
            if sliced[0] {
                self.fit_sections(&sliced, limit, Order::Compact, &mut best)?;
            }
        }
        if let Some(map) = shared
            && self.maps[map].len() < limit
        {
            self.keep_shared(limit, map, cut_padded, &mut best)?;
        }
        Ok(best)
    }

    // Producing an expensive shared map once may leave very little space
    // for its neighbors. Slice more of them, defer upsampling and allow
    // other tensors to occupy rows that are not live yet or have died.
    fn keep_shared(
        &self,
        limit: u32,
        map: usize,
        cut_padded: bool,
        best: &mut Option<Choice>,
    ) -> Result<()> {
        let mut previous = Vec::new();
        for divisor in [8, 16, 24, 32, 64] {
            let mut sliced = self.sliced(limit, divisor, cut_padded);
            sliced[map] = false;
            if sliced == previous {
                continue;
            }
            self.fit_sections(&sliced, limit, Order::Deferred, best)?;
            previous = sliced;
        }
        Ok(())
    }

    fn fit_sections(
        &self,
        sliced: &[bool],
        limit: u32,
        order: Order,
        best: &mut Option<Choice>,
    ) -> Result<Option<u32>> {
        for rows in [64, 48, 32, 24, 20, 16, 12, 10, 8, 6, 4, 3, 2, 1] {
            let Some((program, buffers)) = self.schedule(sliced, rows, None, order)? else {
                break;
            };
            if Choice::place_sections(program, buffers, limit, order, best) {
                return Ok(Some(rows));
            }
        }
        Ok(None)
    }

    // A single congested branch need not force every other branch into
    // tiny bands. Grow one segment at a time, starting with the largest
    // convolutions. Keep a wider band only after placing the whole program.
    fn fit_independent(
        &self,
        sliced: &[bool],
        limit: u32,
        order: Order,
        best: &mut Option<Choice>,
    ) -> Result<()> {
        let Some(rows) = self.fit_sections(sliced, limit, order, best)? else {
            return Ok(());
        };
        let mut segments = self.segments(sliced, rows, None, order);
        let mut candidates = Vec::new();
        for (i, seg) in segments.iter().enumerate() {
            let map = &self.maps[seg.root];
            if seg.range.len() <= rows
                || !map.inputs.iter().any(|&v| sliced[v])
                || matches!(map.ops.as_slice(), [Op::MatMul { .. }])
            {
                continue;
            }
            let mut work = 0;
            let mut calls = 0;
            for (id, requested) in self
                .requests(sliced, seg.root, seg.range)
                .into_iter()
                .enumerate()
            {
                if requested.is_some() {
                    let m = &self.maps[id];
                    for op in &m.ops {
                        work += macs(op, m.len());
                        calls += 1;
                    }
                }
            }
            candidates.push((work, calls, i));
        }
        candidates.sort_unstable_by(|a, b| b.cmp(a));
        // Bound compilation work independently of the number of layers.
        for (_, _, i) in candidates.into_iter().take(16) {
            let height = segments[i].range.len();
            let mut previous = 0;
            for step in [height, rows * 8, rows * 4, rows * 2, rows + 1] {
                if step > height || step == previous {
                    continue;
                }
                previous = step;
                segments[i].step = step;
                if let Some((program, buffers)) = self.schedule_ranges(sliced, None, &segments)?
                    && Choice::place_sections(program, buffers, limit, order, best)
                {
                    break;
                }
                segments[i].step = rows;
            }
        }
        Ok(())
    }

    fn fit(&self, sliced: &[bool], limit: u32) -> Result<Option<Choice>> {
        // Prefer fewer bands, limiting both halo work and plan growth.
        for rows in [64, 48, 32, 24, 20, 16, 12, 8, 4, 2, 1] {
            let Some((program, buffers)) = self.schedule(sliced, rows, None, Order::Original)?
            else {
                break;
            };
            let mut sections = None;
            let (peak, layout) = if let Some(layout) = program.place(limit)? {
                layout
            } else {
                let parts = Sections::new(&program);
                let Some(layout) = parts.place(&program, limit) else {
                    continue;
                };
                sections = Some(parts);
                layout
            };
            let mut choice = Choice {
                program,
                buffers,
                peak,
                layout,
                cache: None,
                sections,
            };
            // A checkpoint must reduce work and pass actual arena placement.
            if let Some(map) = self.repeated_conv(sliced) {
                let target = &self.maps[map];
                let mut previous = 0;
                for parts in [8, 7, 6, 4, 2] {
                    let count = ((limit / 16 * parts) / target.pitch).min(target.height);
                    if count == 0 || count == previous {
                        continue;
                    }
                    previous = count;
                    let cache = Some(Checkpoint {
                        map,
                        rows: Rows {
                            lo: target.height - count,
                            hi: target.height,
                        },
                    });
                    let Some((trial, slots)) =
                        self.schedule(sliced, rows, cache, Order::Deferred)?
                    else {
                        continue;
                    };
                    if trial.work() < choice.program.work()
                        && let Some((peak, layout)) = trial.place(limit)?
                    {
                        choice = Choice {
                            program: trial,
                            buffers: slots,
                            peak,
                            layout,
                            cache,
                            sections: None,
                        };
                    }
                }
            }
            return Ok(Some(choice));
        }
        Ok(None)
    }
}

// The address of a view is resolved only after scheduling every consumer.
#[derive(Clone, Copy)]
struct View {
    id: usize,
    offset: u32,
    len: u32,
}

impl View {
    fn span(self, layout: &[Span]) -> Span {
        let slot = layout[self.id];
        debug_assert!(self.offset + self.len <= slot.len);
        Span {
            start: slot.start + self.offset,
            len: self.len,
        }
    }
}

#[derive(Clone, Copy)]
struct Buffer {
    id: usize,
    rows: Rows,
}

impl Buffer {
    fn view(self, rows: Rows, pitch: u32) -> View {
        debug_assert!(self.rows.lo <= rows.lo && rows.hi <= self.rows.hi);
        View {
            id: self.id,
            offset: (rows.lo - self.rows.lo) * pitch,
            len: rows.len() * pitch,
        }
    }
}

#[derive(Default)]
struct Program {
    names: Vec<String>,
    lives: Vec<Lifetime>,
    calls: Vec<(Op, Vec<View>)>,
}

impl Program {
    fn macs(&self) -> u128 {
        self.calls
            .iter()
            .map(|(op, views)| macs(op, views.last().unwrap().len))
            .sum()
    }

    fn work(&self) -> (u128, u64, usize) {
        let bytes = self
            .calls
            .iter()
            .filter(|(op, _)| matches!(op, Op::ReadInput { .. }))
            .map(|(_, views)| u64::from(views[0].len))
            .sum();
        (self.macs(), bytes, self.calls.len())
    }

    fn streamed(&self) -> bool {
        self.calls
            .iter()
            .any(|(op, _)| matches!(op, Op::ReadInput { .. }))
    }

    // A consumer and its inputs overlap at that step. Rule out impossible
    // candidates before attempting quadratic placement.
    fn fits(&self, limit: u32, lives: impl Iterator<Item = Lifetime>) -> bool {
        let mut delta = vec![0i64; self.calls.len() + 2];
        for life in lives {
            delta[life.first] += i64::from(life.len);
            delta[life.last + 1] -= i64::from(life.len);
        }
        let mut live = 0;
        delta.into_iter().all(|change| {
            live += change;
            live <= i64::from(limit)
        })
    }

    fn place(&self, limit: u32) -> Result<Option<(u32, Vec<Span>)>> {
        if !self.fits(limit, self.lives.iter().copied()) {
            return Ok(None);
        }
        let result = arena::plan_vectors(&self.lives)?;
        Ok((result.0 <= limit).then_some(result))
    }

    fn allocate(&mut self, name: String, len: u32) -> usize {
        let id = self.lives.len();
        self.names.push(name);
        self.lives.push(Lifetime {
            first: usize::MAX,
            last: 0,
            len,
        });
        id
    }

    fn reserve(&mut self, map: &Map, rows: Rows) -> Buffer {
        let name = if rows.len() == map.height {
            map.name.clone()
        } else {
            format!("{}[{}..{}]", map.name, rows.lo, rows.hi)
        };
        let id = self.allocate(name, rows.len() * map.pitch);
        Buffer { id, rows }
    }

    fn emit(&mut self, op: Op, mut inputs: Vec<View>, output: View) {
        inputs.push(output);
        let step = self.calls.len();
        for view in &inputs {
            let life = &mut self.lives[view.id];
            life.first = life.first.min(step);
            life.last = step;
        }
        self.calls.push((op, inputs));
    }

    fn encode(self, layout: &[Span]) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for (mut op, views) in self.calls {
            let (reads, dst) = fields(&mut op).context("unsupported band operation")?;
            ensure!(reads.len() + 1 == views.len(), "band arity");
            for (span, view) in reads.into_iter().chain([dst]).zip(views) {
                *span = view.span(layout);
            }
            bytes.extend(postcard::to_allocvec(&op)?);
        }
        Ok(bytes)
    }
}

impl Graph {
    fn new(
        c: &Compiler<'_>,
        schedule: &[(Node, Option<Node>)],
        groups: Vec<Vec<Op>>,
    ) -> Option<Self> {
        let mut ids = HashMap::new();
        let mut maps = Vec::new();
        let make = |name: &str| {
            let bytes = c.spans.get(name)?.len;
            let element = match c.g.vals.get(name)?.dtype {
                3 => 1,
                5 => 2,
                _ => return None,
            };
            if bytes == 0 {
                return None;
            }
            let (rows, columns) = match *c.shapes.get(name)?.as_slice() {
                [1, h, width, channels] => (h, width.checked_mul(channels)?),
                [1, frames, channels] => (frames, channels),
                _ => (1, bytes as usize / element),
            };
            let height = u32::try_from(rows).ok()?;
            let pitch = u32::try_from(columns.checked_mul(element)?).ok()?;
            if height.checked_mul(pitch)? != bytes {
                return None;
            }
            Some(Map {
                name: name.to_owned(),
                height,
                pitch,
                ops: vec![],
                inputs: vec![],
                axis: Axis::Whole,
            })
        };
        maps.push(make(&c.g.input)?);
        ids.insert(c.g.input.as_str(), 0);
        if schedule.len() != groups.len() {
            return None;
        }
        for ((n, fused), ops) in schedule.iter().zip(groups) {
            // Each Split result has one independent copy. Give each
            // result its own lifetime, just like individual slice nodes.
            let names = &fused.as_ref().unwrap_or(n).outs;
            let results = if names.len() == 1 {
                vec![(&names[0], ops)]
            } else if n.op == "Split" && names.len() == ops.len() {
                names
                    .iter()
                    .zip(ops.into_iter().map(|op| vec![op]))
                    .collect()
            } else {
                return None;
            };
            for (name, mut ops) in results {
                let mut map = make(name)?;
                if ops.is_empty() {
                    return None;
                }
                if n.op == "SubpixelConv2x" {
                    let src = n.ins.first()?;
                    let id = *ids.get(src.as_str())?;
                    if !map.subpixel_rows(&ops, &maps[id], c.spans[src], c.spans[name]) {
                        return None;
                    }
                    map.ops = ops;
                    map.inputs.push(id);
                    map.axis = Axis::Subpixel;
                    ids.insert(name.as_str(), maps.len());
                    maps.push(map);
                    continue;
                }
                for op in &mut ops {
                    // Gemm applies a pointwise filter independently to each
                    // frame. Present time as height so the normal row planner
                    // can reuse the space between a projection and its bias.
                    if n.op == "Gemm" && c.shapes.get(name)?.len() == 3 {
                        let hwc = match op {
                            Op::Conv { hwc, .. }
                            | Op::AlignedConv { hwc, .. }
                            | Op::Wide(
                                WideOp::Conv { hwc, .. }
                                | WideOp::PackedConv { hwc, .. }
                                | WideOp::PackedConvW8 { hwc, .. },
                            ) => hwc,
                            _ => return None,
                        };
                        if hwc[0] == 1 && hwc[1] == map.height {
                            hwc.swap(0, 1);
                        }
                    }
                    let (sources, dst) = fields(op)?;
                    if *dst != c.spans[name] {
                        return None;
                    }
                    for src in sources {
                        // Resolve within this operation, since unrelated values
                        // can occupy the same address at different times.
                        let id = n
                            .ins
                            .iter()
                            .flat_map(|x| {
                                c.joined
                                    .get(x)
                                    .map(|j| j.parts.as_slice())
                                    .unwrap_or(std::slice::from_ref(x))
                            })
                            .find_map(|x| {
                                let id = *ids.get(x.as_str())?;
                                (*src == c.spans[x]).then_some(id)
                            })?;
                        map.inputs.push(id);
                    }
                }
                map.ops = ops;
                map.axis = map.axis(&maps);
                ids.insert(name.as_str(), maps.len());
                maps.push(map);
            }
        }
        let outputs =
            c.g.outputs
                .iter()
                .map(|name| ids.get(name.as_str()).copied())
                .collect::<Option<_>>()?;
        Some(Self {
            maps,
            outputs,
            split_queries: false,
        })
    }

    // Shared maps are useful checkpoints when their inputs are small.
    // A wide sibling that is still needed on both branches can instead
    // be shared within each band by merging the two requests below.
    fn sliced(&self, limit: u32, divisor: u32, cut_padded: bool) -> Vec<bool> {
        self.cuts(limit, divisor, cut_padded, false)
    }

    fn cuts(&self, limit: u32, divisor: u32, cut_padded: bool, cut_splits: bool) -> Vec<bool> {
        let uses = self.consumer_counts();
        let mut fixed = vec![false; self.maps.len()];
        for (i, map) in self.maps.iter().enumerate() {
            let whole = map.axis == Axis::Whole
                || (!cut_padded && matches!(map.axis, Axis::FixedPad3 { .. }));
            fixed[i] |= whole;
            for &index in &map.inputs {
                fixed[index] |= whole;
            }
        }
        for &v in &self.outputs {
            fixed[v] = true;
        }
        self.maps
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let checkpoint = v.len() <= limit / 4
                    && (matches!(v.ops.as_slice(), [Op::Pool { .. }])
                        || (uses[i] > 1
                            && !(cut_splits
                                && v.axis == Axis::Same
                                && matches!(v.ops.as_slice(), [Op::Copy { .. }]))
                            && v.inputs.iter().all(|&j| self.maps[j].len() <= limit / 2)));
                !fixed[i] && (i == 0 || (!checkpoint && v.len() > limit / divisor))
            })
            .collect()
    }

    // Count distinct materialized consumers, not the number of bands. A
    // residual that fans out and joins within one band is already shared.
    fn repeated_conv(&self, sliced: &[bool]) -> Option<usize> {
        let mut uses = vec![0; self.maps.len()];
        for (root, map) in self.maps.iter().enumerate() {
            if sliced[root] || !map.inputs.iter().any(|&v| sliced[v]) {
                continue;
            }
            let rows = Rows {
                lo: 0,
                hi: map.height,
            };
            for (i, need) in self.requests(sliced, root, rows).into_iter().enumerate() {
                if need.is_some() && sliced[i] {
                    uses[i] += 1;
                }
            }
        }
        self.maps
            .iter()
            .enumerate()
            .filter_map(|(i, map)| {
                let [op] = map.ops.as_slice() else {
                    return None;
                };
                let work = macs(op, map.len());
                (uses[i] > 1 && work != 0).then_some((work, i))
            })
            .max()
            .map(|(_, i)| i)
    }

    // Postpone expanded side outputs until their first reader. Preserve the
    // relative order of operations that move to the same slot.
    fn late_order(&self, policy: Order, sliced: &[bool]) -> Vec<usize> {
        let mut at = vec![self.maps.len(); self.maps.len()];
        for (i, map) in self.maps.iter().enumerate().rev() {
            // Avoid keeping a second layout or a depthwise side branch
            // alive while a parallel matrix product occupies the arena.
            let defer = policy != Order::Deferred
                && ((map.axis == Axis::Whole && matches!(map.ops.as_slice(), [Op::Copy { .. }]))
                    || matches!(map.ops.as_slice(), [Op::Conv { groups, .. }] if *groups > 1));
            if !matches!(map.axis, Axis::Enlarge(_))
                && !matches!(map.ops.as_slice(), [Op::Lut { .. }])
                && !defer
            {
                at[i] = i;
            }
            for &j in &map.inputs {
                at[j] = at[j].min(at[i]);
            }
        }
        let mut order: Vec<_> = (0..self.maps.len()).collect();
        order.sort_by_key(|&i| at[i]);
        if matches!(policy, Order::OutputsLast | Order::SmallOutputsFirst) {
            // Only terminal results may move past the rest of the graph.
            let mut terminal = vec![false; self.maps.len()];
            for &i in &self.outputs {
                terminal[i] = self.maps[i].inputs.iter().any(|&v| sliced[v]);
            }
            for map in &self.maps {
                for &v in &map.inputs {
                    terminal[v] = false;
                }
            }
            order.sort_by_key(|&i| {
                if !terminal[i] {
                    0
                } else if policy == Order::SmallOutputsFirst {
                    self.maps[i].len()
                } else {
                    1
                }
            });
        }
        order
    }

    // Requests are monotone in the first output row, including halos.
    // Find the first suffix that can read the saved rows without a seam.
    fn split(&self, sliced: &[bool], root: usize, cache: Checkpoint) -> u32 {
        let height = self.maps[root].height;
        let mut lo = 0;
        let mut hi = height;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.requests(
                sliced,
                root,
                Rows {
                    lo: mid,
                    hi: height,
                },
            )[cache.map]
            {
                None => return height,
                Some(x) if x.lo >= cache.rows.lo => hi = mid,
                _ => lo = mid + 1,
            }
        }
        lo
    }

    fn segments(
        &self,
        sliced: &[bool],
        rows: u32,
        cache: Option<Checkpoint>,
        policy: Order,
    ) -> Vec<Segment> {
        let mut out = Vec::new();
        let mut stored = false;
        let order = if policy == Order::Original {
            (0..self.maps.len()).collect()
        } else {
            self.late_order(policy, sliced)
        };
        for root in order {
            if sliced[root] {
                continue;
            }
            let map = &self.maps[root];
            let all = Rows {
                lo: 0,
                hi: map.height,
            };
            let mut prefix = Segment {
                root,
                range: all,
                step: rows,
                reuse: false,
            };
            if let Some(c) = cache
                && map.inputs.iter().any(|&i| sliced[i])
            {
                if !matches!(map.ops.as_slice(), [Op::Pool { .. }]) {
                    prefix.step *= 2;
                }
                if root > c.map {
                    prefix.range.hi = self.split(sliced, root, c);
                }
                if prefix.range.hi < map.height {
                    let step = (rows / 2).max(1);
                    let suffix = Segment {
                        root,
                        step,
                        range: Rows {
                            lo: prefix.range.hi,
                            ..all
                        },
                        reuse: true,
                    };
                    // Produce the saved part last on the first pass and
                    // consume it first on the return pass. Its slot can then
                    // be reused by wider bands for the unsaved rows.
                    if !stored {
                        out.push(prefix);
                        out.push(Segment {
                            root: c.map,
                            range: c.rows,
                            step,
                            reuse: false,
                        });
                        out.push(suffix);
                        stored = true;
                        continue;
                    }
                    out.push(suffix);
                }
            }
            out.push(prefix);
        }
        out
    }

    fn schedule(
        &self,
        sliced: &[bool],
        rows: u32,
        cache: Option<Checkpoint>,
        policy: Order,
    ) -> Result<Option<(Program, Vec<Option<Buffer>>)>> {
        let segments = self.segments(sliced, rows, cache, policy);
        self.schedule_ranges(sliced, cache, &segments)
    }

    fn schedule_ranges(
        &self,
        sliced: &[bool],
        cache: Option<Checkpoint>,
        segments: &[Segment],
    ) -> Result<Option<(Program, Vec<Option<Buffer>>)>> {
        let mut program = Program::default();
        let mut buffers = vec![None; self.maps.len()];
        let mut saved = None;
        for &Segment {
            root,
            range,
            step,
            reuse,
        } in segments
        {
            if range.lo == range.hi {
                continue;
            }
            let map = &self.maps[root];
            let all = Rows {
                lo: 0,
                hi: map.height,
            };
            let output = if sliced[root] {
                program.reserve(map, range)
            } else {
                buffers[root].unwrap_or_else(|| program.reserve(map, all))
            };
            if root == 0 && map.ops.is_empty() {
                program.lives[output.id].first = 0;
            } else if !map.inputs.iter().any(|&i| sliced[i]) && !sliced[root] {
                self.emit(&mut program, &buffers, root, output, None)?;
            } else {
                let mut local = sliced.to_vec();
                if reuse {
                    let index = cache.context("missing checkpoint")?.map;
                    buffers[index] = saved;
                    local[index] = false;
                }
                // One attention head may be much larger than an image band.
                let step = if matches!(map.ops.as_slice(), [Op::MatMul { .. }]) {
                    1
                } else {
                    step
                };
                for lo in (range.lo..range.hi).step_by(step as usize) {
                    let wanted = Rows {
                        lo,
                        hi: lo.saturating_add(step).min(range.hi),
                    };
                    self.band(&mut program, &mut buffers, &local, root, output, wanted)?;
                    if program.calls.len() > 4096 {
                        return Ok(None);
                    }
                }
            }
            if sliced[root] {
                saved = Some(output);
            }
            buffers[root] = Some(output);
        }
        for &index in &self.outputs {
            let id = buffers[index].context("missing band output")?.id;
            program.lives[id].last = program.calls.len();
        }
        Ok(Some((program, buffers)))
    }

    fn requests(&self, sliced: &[bool], root: usize, wanted: Rows) -> Vec<Option<Rows>> {
        // Backwards propagation unions the halo of every path to a given
        // producer. Then emit in topological order, once per producer.
        let mut needed = vec![None; root + 1];
        needed[root] = Some(wanted);
        for i in (0..=root).rev() {
            let Some(request) = needed[i] else { continue };
            let m = &self.maps[i];
            let (x, _) = m.axis.window(request, m.height);
            for (operand, &v) in m.inputs.iter().enumerate() {
                if sliced[v] {
                    let x = m.axis.operand(operand, x);
                    needed[v] = Some(needed[v].map_or(x, |y| x.union(y)));
                }
            }
        }
        needed
    }

    fn band(
        &self,
        program: &mut Program,
        buffers: &mut [Option<Buffer>],
        sliced: &[bool],
        root: usize,
        output: Buffer,
        wanted: Rows,
    ) -> Result<()> {
        let needed = self.requests(sliced, root, wanted);
        if self.split_queries
            && matches!(self.maps[root].ops.as_slice(), [Op::MatMul { .. }])
            && self
                .attention_band(program, buffers, &needed, output, wanted)
                .is_some()
        {
            return Ok(());
        }
        for (i, request) in needed.into_iter().enumerate() {
            let Some(request) = request else { continue };
            let map = &self.maps[i];
            let (x, y) = map.axis.window(request, map.height);
            let direct = i == root && y == wanted;
            let dest = if direct {
                output
            } else {
                program.reserve(map, y)
            };
            self.emit(program, buffers, i, dest, Some((x, y)))?;
            if i == root && !direct {
                let blank = Span { start: 0, len: 0 };
                program.emit(
                    Op::PadCopy {
                        src: blank,
                        dst: blank,
                        prefix: 0,
                    },
                    vec![dest.view(wanted, map.pitch)],
                    output.view(wanted, map.pitch),
                );
            }
            buffers[i] = Some(dest);
        }
        Ok(())
    }

    fn emit(
        &self,
        program: &mut Program,
        buffers: &[Option<Buffer>],
        index: usize,
        dest: Buffer,
        window: Option<(Rows, Rows)>,
    ) -> Result<()> {
        let map = &self.maps[index];
        if map.axis == Axis::Subpixel {
            let id = map.inputs[0];
            let input = buffers[id].context("subpixel input")?;
            let rows = window.map_or(dest.rows, |w| w.1);
            ensure!(
                input.rows.lo <= rows.lo / 2 && rows.hi.div_ceil(2) <= input.rows.hi,
                "missing subpixel rows"
            );
            let row = |lo| Rows { lo, hi: lo + 1 };
            for y in rows.lo..rows.hi {
                program.emit(
                    map.ops[y as usize].clone(),
                    vec![input.view(row(y / 2), self.maps[id].pitch)],
                    dest.view(row(y), map.pitch),
                );
            }
            return Ok(());
        }
        let mut sources = map.inputs.iter();
        for original in &map.ops {
            let mut op = original.clone();
            let mut inputs = Vec::new();
            for _ in fields(&mut op).context("band fields")?.0 {
                let &v = sources.next().context("band input")?;
                let buf = buffers[v].context("band buffer")?;
                let x = window.map_or(buf.rows, |p| map.axis.operand(inputs.len(), p.0));
                ensure!(
                    buf.rows.lo <= x.lo && x.hi <= buf.rows.hi,
                    "missing halo rows"
                );
                inputs.push(buf.view(x, self.maps[v].pitch));
            }
            let y = if let Some((x, y)) = window {
                map.crop(&mut op, x, y);
                y
            } else {
                dest.rows
            };
            program.emit(op, inputs, dest.view(y, map.pitch));
        }
        Ok(())
    }
}
