//! ESP-DL zero insertion on the spatial axes of NWC and NHWC tensors.
use super::reader::{Graph, Node};
use anyhow::{Context, Result, ensure};
use nomi::{graph::Span, qgraph::Op};
use std::collections::{HashMap, HashSet};

pub(super) fn geometry(n: &Node, rank: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    ensure!(matches!(rank, 3 | 4), "InsertZeros requires NWC or NHWC");
    let spatial = rank - 2;
    let expand = |name| -> Result<Vec<usize>> {
        let values = n.ints(name)?;
        ensure!(
            values.len() == 1 || values.len() == spatial,
            "invalid InsertZeros {name}"
        );
        (0..spatial)
            .map(|i| Ok(values[i % values.len()].try_into()?))
            .collect()
    };
    let stride = expand("stride")?;
    ensure!(!stride.contains(&0), "zero InsertZeros stride");
    Ok((stride, expand("output_padding")?))
}

/// Fold a private zero grid into its convolution before assigning tensor lifetimes.
pub(super) fn fuse(g: &mut Graph<'_>, shapes: &HashMap<String, Vec<usize>>) -> Result<()> {
    let mut grids = HashMap::new();
    for n in &g.nodes {
        if n.op == "InsertZeros" && shapes[&n.ins[0]].len() == 4 {
            let (stride, padding) = geometry(n, 4)?;
            if stride == [2, 2] && padding == [0, 0] {
                grids.insert(n.outs[0].clone(), n.ins[0].clone());
            }
        }
    }
    if grids.is_empty() {
        return Ok(());
    }
    let mut uses = HashMap::new();
    for name in g.nodes.iter().flat_map(|n| &n.ins).chain(&g.outputs) {
        if grids.contains_key(name) {
            *uses.entry(name.clone()).or_insert(0usize) += 1;
        }
    }
    let mut folded = HashSet::new();
    for conv in &mut g.nodes {
        if conv.op == "Conv"
            && let Some(source) = grids.get(&conv.ins[0])
            && uses[&conv.ins[0]] == 1
            && super::geometry(conv)? == ([2, 2], [1, 1], [1, 1])
            && conv.int("group")? == 1
            && (shapes[&conv.outs[0]][3].is_multiple_of(16)
                || (shapes[&conv.outs[0]][3] == 1
                    && shapes[source][3].is_multiple_of(16)
                    && shapes[source][3] <= nomi::qgraph::PATCH_CAPACITY))
        {
            // InsertZeros copies the integer codes verbatim even if the
            // exporter assigns the grid a different exponent. Preserve the
            // scale used by this convolution without changing other readers.
            let exp = g.vals[&conv.ins[0]].exp;
            conv.attrs.insert(
                "grid_exponent".into(),
                super::reader::Attr::Int(i64::from(exp)),
            );
            folded.insert(std::mem::replace(&mut conv.ins[0], source.clone()));
            conv.op = "SubpixelConv2x".into();
        }
    }
    g.nodes
        .retain(|n| n.op != "InsertZeros" || !folded.contains(&n.outs[0]));
    Ok(())
}

/// For output (2y+dy, 2x+dx), only tap (1-dy, 1-dx) reads a non-inserted pixel.
/// Place the two horizontal phases side by side in the pointwise filter bank.
/// Its output channels then land directly at consecutive NHWC output pixels.
pub(super) fn phase_weights(packed: &[u8], channels: usize) -> Vec<u8> {
    let tap_bytes = channels * 16;
    if packed.len() == 4 * channels {
        // Each input pixel produces two adjacent scores per row. Keep
        // both filter phases in the first two lanes of a PIE vector.
        let mut banks = vec![0; 2 * tap_bytes];
        for dy in 0..2 {
            for dx in 0..2 {
                let tap = (1 - dy) * 2 + (1 - dx);
                for c in 0..channels {
                    banks[dy * tap_bytes + c * 16 + dx] = packed[tap * channels + c];
                }
            }
        }
        return banks;
    }
    let mut banks = Vec::with_capacity(packed.len());
    for dy in 0..2 {
        for dx in 0..2 {
            let start = ((1 - dy) * 2 + (1 - dx)) * tap_bytes;
            for panel in packed.chunks_exact(4 * tap_bytes) {
                banks.extend_from_slice(&panel[start..start + tap_bytes]);
            }
        }
    }
    banks
}

pub(super) fn project_rows(
    [height, width, channels]: [u32; 3],
    src: Span,
    dst: Span,
    weights: Span,
    bias: Span,
    shifts: Span,
    lut: Option<Span>,
) -> Result<Vec<Op>> {
    let row = |s: Span, index: u32, count: u32| -> Result<Span> {
        ensure!(count != 0 && s.len.is_multiple_of(count) && index < count);
        let len = s.len / count;
        Ok(Span {
            start: s.start.checked_add(index * len).context("row offset")?,
            len,
        })
    };
    let rows = height.checked_mul(2).context("expanded height")?;
    (0..rows)
        .map(|y| {
            if shifts.len == 2 {
                return Ok(Op::AlignedConv {
                    src: row(src, y / 2, height)?,
                    dst: row(dst, y, rows)?,
                    weights: row(weights, y % 2, 2)?,
                    bias,
                    shifts,
                    hwc: [1, width, channels],
                    kernel: [1, 1],
                    stride: [1, 1],
                    pad: [0, 0],
                    groups: 1,
                    lut,
                });
            }
            Ok(Op::Conv {
                src: row(src, y / 2, height)?,
                dst: row(dst, y, rows)?,
                weights: row(weights, y % 2, 2)?,
                bias,
                shifts,
                hwc: [1, width, channels],
                kernel: [1, 1],
                stride: [1, 1],
                pad: [0, 0],
                groups: 1,
                lut,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::espdl::{
        PlanMode, compile_graph,
        reader::{Attr, Graph, Value},
    };
    use std::collections::HashMap;

    fn graph(shape: &[usize], stride: &[i64], pad: &[i64]) -> Graph<'static> {
        let insert = Node {
            name: "insert".into(),
            op: "InsertZeros".into(),
            ins: vec!["x".into()],
            outs: vec!["z".into()],
            attrs: HashMap::from([
                ("quant_type".into(), Attr::Text("S8".into())),
                ("stride".into(), Attr::Ints(stride.to_vec())),
                ("output_padding".into(), Attr::Ints(pad.to_vec())),
            ]),
        };
        let value = Value {
            dims: shape.to_vec(),
            exp: -3,
            dtype: 3,
        };
        Graph {
            nodes: vec![insert],
            input: "x".into(),
            outputs: vec!["z".into()],
            vals: HashMap::from([("x".into(), value.clone()), ("z".into(), value)]),
            constants: HashMap::new(),
        }
    }

    fn run(pack: &[u8], input: &[i8]) -> Vec<Vec<i8>> {
        let model = nomi::qgraph::Model::load(pack).unwrap();
        let mut arena = vec![-101; model.arena_bytes()];
        model.input_mut(&mut arena).unwrap().copy_from_slice(input);
        model.run(&mut arena).unwrap();
        (0..model.output_count())
            .map(|i| model.output(i).unwrap().0.read(&arena).unwrap().to_vec())
            .collect()
    }

    #[test]
    fn strided_copy_preserves_batches_channels_and_trailing_padding() {
        let g = graph(&[2, 2, 2], &[3], &[1]);
        let pack = compile_graph(g, "s3", PlanMode::Full, None).unwrap();
        assert_eq!(
            run(&pack, &[1, 2, 3, 4, -1, -2, -3, -4])[0],
            [
                1, 2, 0, 0, 0, 0, 3, 4, 0, 0, -1, -2, 0, 0, 0, 0, -3, -4, 0, 0
            ]
        );
        let g = graph(&[1, 2, 2, 1], &[2], &[0, 1]);
        let pack = compile_graph(g, "p4", PlanMode::Full, None).unwrap();
        assert_eq!(
            run(&pack, &[1, 2, 3, 4])[0],
            [1, 0, 2, 0, 0, 0, 0, 0, 3, 0, 4, 0]
        );
    }

    #[test]
    fn private_grid_projections_match_observable_dense_grid() {
        for (ic, oc, exp) in [(3, 32, -3), (16, 16, -2), (16, 1, -3), (32, 1, -5)] {
            check_grid(ic, oc, exp);
        }
    }

    fn check_grid(ic: usize, oc: usize, input_exp: i32) {
        use crate::espdl::reader::Tensor;
        let (h, w) = (3, 5);
        let weights: Vec<u8> = (0..4 * ic * oc)
            .map(|i| (((i * 17 + i / 7) % 19) as i8 - 9) as u8)
            .collect();
        let bias: Vec<u8> = (0..oc as i32)
            .flat_map(|i| (i * 3 - 30).to_le_bytes())
            .collect();
        let exps: Vec<i32> = (0..oc).map(|i| -3 - (i % 3) as i32).collect();
        let make_graph = |export_grid| {
            let mut g = graph(&[1, h, w, ic], &[2], &[0]);
            g.vals.get_mut("x").unwrap().exp = input_exp;
            let conv = Node {
                name: "upsample".into(),
                op: "Conv".into(),
                ins: ["z", "w", "b"].map(String::from).to_vec(),
                outs: vec!["y".into()],
                attrs: HashMap::from([
                    ("quant_type".into(), Attr::Text("S8".into())),
                    ("activation".into(), Attr::Text("Linear".into())),
                    ("group".into(), Attr::Int(1)),
                    ("kernel_shape".into(), Attr::Ints(vec![2, 2])),
                    ("dilations".into(), Attr::Ints(vec![1, 1])),
                    ("strides".into(), Attr::Ints(vec![1, 1])),
                    ("pads".into(), Attr::Ints(vec![1; 4])),
                ]),
            };
            g.nodes.push(conv);
            g.outputs = vec!["y".into()];
            if export_grid {
                g.outputs.push("z".into());
            }
            g.vals.insert(
                "y".into(),
                Value {
                    dims: vec![1, 2 * h, 2 * w, oc],
                    exp: -3,
                    dtype: 3,
                },
            );
            g.constants.insert(
                "w".into(),
                Tensor {
                    dims: vec![2, 2, ic, oc],
                    exp: exps.clone(),
                    raw: &weights,
                    dtype: 3,
                },
            );
            g.constants.insert(
                "b".into(),
                Tensor {
                    dims: vec![oc],
                    exp: exps.iter().map(|e| e - 3).collect(),
                    raw: &bias,
                    dtype: 6,
                },
            );
            g
        };
        let input: Vec<i8> = (0..h * w * ic)
            .map(|i| ((i * 67 + 13) % 256) as i8)
            .collect();
        for chip in ["s3", "p4"] {
            let dense = compile_graph(make_graph(true), chip, PlanMode::Full, None).unwrap();
            let fused = compile_graph(make_graph(false), chip, PlanMode::Full, None).unwrap();
            assert_eq!(run(&fused, &input)[0], run(&dense, &input)[0]);
            let model = nomi::qgraph::Model::load(&fused).unwrap();
            assert_eq!(model.operations().count(), 2 * h);
            assert!(model.operations().all(|op| match op.unwrap() {
                Op::Conv { kernel: [1, 1], .. } => oc >= 16,
                Op::AlignedConv { kernel: [1, 1], .. } => oc == 1,
                _ => false,
            }));
            if oc != 32 {
                continue;
            }

            // A pooled consumer needs exactly two adjacent phases per
            // source row. The complete 1,920-byte grid cannot fit.
            let mut pooled = make_graph(false);
            pooled.nodes.push(crate::espdl::test_graph::node(
                "MaxPool",
                &["y"],
                "pooled",
                &[
                    ("kernel_shape", Attr::Ints(vec![2; 2])),
                    ("strides", Attr::Ints(vec![2; 2])),
                    ("pads", Attr::Ints(vec![0; 4])),
                ],
            ));
            pooled.outputs = vec!["pooled".into()];
            pooled.vals.insert(
                "pooled".into(),
                Value {
                    dims: vec![1, h, w, oc],
                    exp: -3,
                    dtype: 3,
                },
            );
            let full = compile_graph(pooled.clone(), chip, PlanMode::Full, None).unwrap();
            let budget = compile_graph(pooled, chip, PlanMode::Budget(1248), None).unwrap();
            assert!(nomi::qgraph::Model::load(&budget).unwrap().arena_bytes() <= 1248);
            assert_eq!(run(&budget, &input), run(&full, &input));
        }
    }

    #[test]
    fn reject_invalid_stride_and_preserve_codes_when_the_exporter_changes_scale() {
        for stride in [&[0, 1][..], &[-1][..], &[][..], &[1, 1, 1][..]] {
            assert!(
                compile_graph(
                    graph(&[1, 2, 2, 1], stride, &[0]),
                    "s3",
                    PlanMode::Full,
                    None
                )
                .is_err()
            );
        }
        let mut g = graph(&[1, 2, 2, 1], &[2], &[0]);
        g.vals.get_mut("z").unwrap().exp += 1;
        let plan = compile_graph(g, "s3", PlanMode::Full, None).unwrap();
        let model = nomi::qgraph::Model::load(&plan).unwrap();
        let mut arena = vec![0; model.arena_bytes()];
        model
            .input_mut(&mut arena)
            .unwrap()
            .copy_from_slice(&[1, -2, 3, -4]);
        model.run(&mut arena).unwrap();
        assert_eq!(
            model.output(0).unwrap().0.read(&arena).unwrap(),
            &[1, 0, -2, 0, 0, 0, 3, 0, -4]
        );
    }
}
