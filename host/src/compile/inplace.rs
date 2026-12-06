//! Reuse dying CHW tensors where a memory-budgeted schedule exceeds its limit.
use super::{Donation, Layout, Plan, View, elements};
use crate::{
    arena,
    onnx::{Graph, Node},
};
use anyhow::{Context, Result};
use nomi::graph::Span;
use std::collections::{HashMap, HashSet};

fn scratch_elements(node: &Node, shape: &[u32]) -> Option<u32> {
    let &[1, channels, h, w] = shape else {
        return None;
    };
    let attr = |name: &str| node.attrs.iter().find(|a| a.name == name);
    let group = attr("group").map_or(1, |a| a.int);
    let stride = attr("strides").map_or(&[1, 1][..], |a| &a.ints);
    let pads = attr("pads").map_or(&[0, 0, 0, 0][..], |a| &a.ints);
    let plane = h.checked_mul(w)?;
    match (attr("kernel_shape")?.ints.as_slice(), stride, pads) {
        ([1, 1], [1, 1], [0, 0, 0, 0]) if group == 1 => channels.checked_mul(plane.min(32)),
        ([3, 3], [1, 1], [1, 1, 1, 1]) if group == i64::from(channels) => Some(plane),
        _ => None,
    }
}

pub(super) fn fit(
    plan: &mut Plan,
    graph: &Graph,
    nodes: &[(Node, bool)],
    bytes: u64,
) -> Result<()> {
    let layout = &mut plan.layout;
    let mut life = layout.lifetimes.clone();
    let mut views = layout.views.clone();
    let immutable_roots: HashSet<_> = views.values().map(|v| v.owner.clone()).collect();
    let mut scratch = HashMap::new();
    let mut pressure = vec![0u64; nodes.len()];
    for a in life.values() {
        for p in pressure.iter_mut().take(a.last + 1).skip(a.first) {
            *p += u64::from(a.len) * 4;
        }
    }
    let over = pressure.iter().any(|&p| p > bytes);
    for (i, (node, _)) in nodes.iter().enumerate() {
        if node.kind != "Conv"
            || (over && pressure[i] <= bytes)
            || plan.pairs.contains(&i)
            || i.checked_sub(1).is_some_and(|p| plan.pairs.contains(&p))
        {
            continue;
        }
        let (Some(input), [output]) = (node.input.first(), node.output.as_slice()) else {
            continue;
        };
        if input == &graph.inputs[0].name
            || plan.joins.contains_key(input)
            || immutable_roots.contains(input)
            || immutable_roots.contains(output)
            || (views.contains_key(input) && !scratch.contains_key(input))
            || layout.lifetimes[input].last != i
            || layout.shapes[input] != layout.shapes[output]
        {
            continue;
        }
        let Some(work) = scratch_elements(node, &layout.shapes[input]) else {
            continue;
        };
        let root = views.get(input).map_or(input, |v| &v.owner).clone();
        let len = elements(&layout.shapes[input])?;
        let last = life[output].last;
        let owner = life.get_mut(&root).context("missing donor")?;
        owner.last = owner.last.max(last);
        owner.len = owner
            .len
            .max(len.checked_add(work).context("in-place scratch size")?);
        life.get_mut(output).unwrap().len = 0;
        views.insert(
            output.clone(),
            View {
                owner: root,
                offset: 0,
                len,
            },
        );
        scratch.insert(output.clone(), (input, work));
    }
    if scratch.is_empty() {
        return Ok(());
    }
    // Use the same deterministic order and inclusive lifetimes as the base plan.
    let names: Vec<_> = std::iter::once(&graph.inputs[0].name)
        .chain(nodes.iter().flat_map(|(n, _)| &n.output))
        .collect();
    let mut intervals: Vec<_> = names.iter().map(|name| life[*name]).collect();
    if let Some((_, extra)) = layout.input_scratch {
        intervals.push(extra);
    }
    let (peak, assigned) = arena::plan(&intervals)?;
    if peak >= layout.peak {
        return Ok(());
    }
    let mut spans = layout.spans.clone();
    for (name, span) in names.iter().zip(&assigned) {
        spans.get_mut(*name).unwrap().start = span.start;
    }
    for (name, view) in &views {
        let start = spans[&view.owner].start + view.offset;
        spans.get_mut(name).unwrap().start = start;
    }
    let mut donations = HashMap::new();
    for (name, (input, len)) in scratch {
        let data = spans[&name];
        donations.insert(
            name,
            Donation {
                from: input.clone(),
                last_read: layout.lifetimes[input].last,
                scratch: Span {
                    start: data.start.checked_add(data.len).context("scratch offset")?,
                    len,
                },
            },
        );
    }
    let input_scratch = layout
        .input_scratch
        .map(|(_, l)| (assigned[names.len()], l));
    *layout = Layout {
        lifetimes: life,
        views,
        spans,
        peak,
        input_scratch,
        donations,
        shapes: std::mem::take(&mut layout.shapes),
    };
    Ok(())
}
