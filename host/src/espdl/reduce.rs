//! Reduce quantized frame sequences without materializing widened copies.
use super::{Graph, Node, reader::Attr};
use std::collections::{HashMap, HashSet};

fn reduction(
    g: &Graph<'_>,
    shapes: &HashMap<String, Vec<usize>>,
    producers: &HashMap<&str, &Node>,
    mean: &Node,
) -> Option<(Node, Vec<String>)> {
    let [input, axes] = mean.ins.as_slice() else {
        return None;
    };
    let [1, frames, channels] = *shapes.get(input)?.as_slice() else {
        return None;
    };
    if mean.op != "ReduceMean"
        || frames == 0
        || channels == 0
        || g.vals.get(input)?.dtype != 5
        || g.vals.get(&mean.outs[0])?.dtype != 5
        || g.constants.get(axes)?.ints().ok()? != [1]
    {
        return None;
    }
    let mut folded = mean.clone();
    folded.op = "FrameMean".into();
    let exponent = g.vals[input].exp;
    folded
        .attrs
        .insert("input_exp".into(), Attr::Int(exponent.into()));
    let mut removable = vec![input.clone()];
    let mut wide = input;
    let producer = producers.get(input.as_str())?;
    if producer.op == "Mul" {
        // The P4 binary kernel rounds the integer product directly only
        // for complete eight-lane blocks and a power-of-two scale.
        let [a, b] = producer.ins.as_slice() else {
            return None;
        };
        if a != b || !frames.checked_mul(channels)?.is_multiple_of(8) {
            return None;
        }
        let sub = producers.get(a.as_str())?;
        let [left, center] = sub.ins.as_slice() else {
            return None;
        };
        let delta = g.vals.get(a)?;
        let shift = exponent.checked_sub(delta.exp.checked_mul(2)?)?;
        if sub.op != "Sub"
            || !(1..=31).contains(&shift)
            || delta.dtype != 5
            || g.vals.get(center)?.dtype != 5
            || shapes.get(center)?.as_slice() != [1, 1, channels]
            || shapes.get(a)? != shapes.get(input)?
            || shapes.get(left)? != shapes.get(input)?
        {
            return None;
        }
        folded
            .attrs
            .insert("square_shift".into(), Attr::Int(shift.into()));
        folded.ins[1].clone_from(center);
        removable.push(a.clone());
        removable.push(left.clone());
        wide = left;
    } else {
        folded.ins.truncate(1);
    }
    let expand = producers.get(wide.as_str())?;
    let [x, params @ ..] = expand.ins.as_slice() else {
        return None;
    };
    let shift = g.vals.get(x)?.exp.checked_sub(g.vals[wide].exp)?;
    if expand.op != "RequantizeLinear"
        || !(0..=8).contains(&shift)
        || g.vals[x].dtype != 3
        || g.vals[wide].dtype != 5
        || shapes.get(x)? != shapes.get(input)?
        || !params.iter().all(|p| g.constants.contains_key(p))
    {
        return None;
    }
    folded.ins[0].clone_from(x);
    folded.attrs.insert("widen".into(), Attr::Int(shift.into()));
    Some((folded, removable))
}

pub(super) fn fold(g: &mut Graph<'_>, shapes: &HashMap<String, Vec<usize>>) {
    if !g.nodes.iter().any(|n| n.op == "ReduceMean") {
        return;
    }
    let producers: HashMap<_, _> = g
        .nodes
        .iter()
        .filter(|n| n.outs.len() == 1)
        .map(|n| (n.outs[0].as_str(), n))
        .collect();
    let mut rewrites = HashMap::new();
    let mut candidates = HashSet::new();
    for (i, n) in g
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op == "ReduceMean")
    {
        if let Some((op, names)) = reduction(g, shapes, &producers, n) {
            rewrites.insert(i, op);
            candidates.extend(names);
        }
    }
    if rewrites.is_empty() {
        return;
    }
    for (i, op) in rewrites {
        g.nodes[i] = op;
    }
    // Shared conversions and exported intermediates remain observable.
    let mut needed: HashSet<_> = g.outputs.iter().cloned().collect();
    let mut kept = Vec::new();
    for n in std::mem::take(&mut g.nodes).into_iter().rev() {
        if let [output] = n.outs.as_slice()
            && candidates.contains(output)
            && !needed.contains(output)
        {
            continue;
        }
        needed.extend(n.ins.iter().cloned());
        kept.push(n);
    }
    kept.reverse();
    g.nodes = kept;
}

#[cfg(test)]
mod tests {
    use super::super::{
        PlanMode, compile_graph,
        reader::{Attr, Tensor},
        test_graph::{graph, node, run},
    };
    use nomi::qgraph::{Model, Op, wide::WideOp};
    #[test]
    fn quantized_frame_statistics_preserve_each_rounded_square_and_visible_intermediates() {
        let axis = 1i64.to_le_bytes();
        for (frames, channels, shift) in
            [(17, 16, 8), (31, 24, 7), (24, 7, 0), (9, 5, 8), (15, 32, 9)]
        {
            let mut g = graph(
                &[1, frames, channels],
                vec![
                    node("RequantizeLinear", &["x"], "wide", &[]),
                    node(
                        "ReduceMean",
                        &["wide", "axes"],
                        "center",
                        &[("keepdims", Attr::Int(1))],
                    ),
                    node("Sub", &["wide", "center"], "delta", &[]),
                    node("Mul", &["delta", "delta"], "sq", &[]),
                    node(
                        "ReduceMean",
                        &["sq", "axes"],
                        "average",
                        &[("keepdims", Attr::Int(0))],
                    ),
                ],
                &["center", "average"],
            );
            for n in &mut g.nodes {
                n.attrs
                    .insert("quant_type".into(), Attr::Text("S16".into()));
            }
            g.constants.insert(
                "axes".into(),
                Tensor {
                    raw: &axis,
                    dtype: 7,
                    exp: vec![],
                    dims: vec![1],
                },
            );
            for (name, v) in &mut g.vals {
                if name != "x" {
                    v.dtype = 5;
                    v.exp = if matches!(name.as_str(), "sq" | "average") {
                        15 - 2 * shift
                    } else {
                        -shift
                    };
                }
            }
            let mut observable = g.clone();
            observable
                .outputs
                .extend(["wide", "delta", "sq"].map(String::from));
            let input: Vec<_> = (0..frames * channels)
                .map(|i| match i % 5 {
                    0 => -128,
                    1 => 127,
                    _ => (i * 71 + i / 7) as i8,
                })
                .collect();
            for mode in [PlanMode::Full, PlanMode::Small] {
                let pack = compile_graph(g.clone(), "p4", mode, None).unwrap();
                let model = Model::load(&pack).unwrap();
                let reference = compile_graph(observable.clone(), "p4", mode, None).unwrap();
                let baseline = run(&Model::load(&reference).unwrap(), &input);
                let actual = run(&model, &input);
                assert_eq!(actual, baseline[..2]);
                let reduced = model.operations().any(|op| {
                    matches!(
                        op,
                        Ok(Op::Wide(WideOp::FrameMean {
                            square: Some(_),
                            ..
                        }))
                    )
                });
                assert_eq!(reduced, shift <= 8 && (frames * channels).is_multiple_of(8));
                // Check both reductions against the original expanded INT16 values.
                for (result, expanded) in [(0, 2), (1, 4)] {
                    for c in 0..channels {
                        let sum: i64 = (0..frames)
                            .map(|f| {
                                let at = 2 * (f * channels + c);
                                i64::from(i16::from_le_bytes([
                                    baseline[expanded][at] as u8,
                                    baseline[expanded][at + 1] as u8,
                                ]))
                            })
                            .sum();
                        let expected = (sum as f32 * (1. / frames as f32)).round_ties_even() as i16;
                        let got = i16::from_le_bytes([
                            actual[result][2 * c] as u8,
                            actual[result][2 * c + 1] as u8,
                        ]);
                        assert_eq!(got, expected);
                    }
                }
            }
        }
    }
}
