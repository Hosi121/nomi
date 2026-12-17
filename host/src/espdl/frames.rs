//! Bound the workspace for a per-frame mask, projection and LayerNorm.
//! Only byte-preserving aliases may lie between the three operations.
use super::{Compiler, Graph, Lifetime, Node, Op, Step, tiles::sub};
use anyhow::{Result, bail};
use nomi::qgraph::{tensor::TensorOp, transformer::TransformerOp, wide::Operand};
use std::collections::HashMap;

mod selection;
use selection::Selection;

pub(super) struct Sequence {
    projection: usize,
    selection: Option<Selection>,
    pub end: usize,
    rows: u32,
    band: u32,
}

impl Sequence {
    pub(super) fn plan(
        window: &[usize],
        steps: &[Step<'_>],
        g: &Graph<'_>,
        shapes: &HashMap<String, Vec<usize>>,
        ids: &HashMap<&str, usize>,
        owners: &[usize],
        life: &mut [Lifetime],
    ) -> Option<Self> {
        let &[first, projection, end] = window else {
            return None;
        };
        let [mul, gemm, norm] = [first, projection, end].map(|i| steps[i].n);
        if mul.op != "Mul"
            || gemm.op != "Gemm"
            || norm.op != "LayerNormalization"
            || window.iter().any(|&i| steps[i].fused.is_some())
        {
            return None;
        }
        let [x, mask] = mul.ins.as_slice() else {
            return None;
        };
        let mask = g.constants.get(mask)?;
        let [batch @ .., rows, channels] = shapes[x].as_slice() else {
            return None;
        };
        let feature = |name: &String| {
            let shape = &shapes[name];
            g.vals[name].dtype == 3 && shape.last() == Some(channels)
        };
        if *rows < 4
            || !channels.is_multiple_of(16)
            || batch.iter().any(|&n| n != 1)
            || mask.dtype != 3
            || mask.raw.len() != *rows
            || !mask.dims.ends_with(&[*rows, 1])
            || shapes[x] != shapes[&mul.outs[0]]
            || ![mul, gemm, norm]
                .iter()
                .all(|n| feature(&n.ins[0]) && feature(&n.outs[0]))
        {
            return None;
        }
        let id = |name: &String| ids[name.as_str()];
        let source = owners[id(x)];
        let [a, b, dst] = [mul, gemm, norm].map(|n| id(&n.outs[0]));
        // Consumers of any alias extend the root lifetime. Neither scratch
        // buffer can be exposed or read after its immediate consumer.
        if owners[id(&gemm.ins[0])] != a
            || owners[id(&norm.ins[0])] != b
            || life[a].last != projection
            || life[b].last != end
            || [a, b, dst].iter().any(|&i| life[i].len != life[source].len)
        {
            return None;
        }
        let rows = u32::try_from(*rows).ok()?;
        // Two scratch buffers of one fifth each reduce a three-tensor
        // working set to 2.4 tensors, without recomputing any rows.
        let band = rows.div_ceil(5);
        let len = band.checked_mul(u32::try_from(*channels).ok()?)?;
        life[source].last = life[source].last.max(end);
        life[a] = Lifetime {
            first,
            last: end,
            len,
        };
        life[b] = life[a];
        life[dst].first = first;
        Some(Self {
            projection,
            selection: None,
            end,
            rows,
            band,
        })
    }

    pub(super) fn emit(
        &self,
        c: &mut Compiler<'_>,
        scheduled: &[(Node, Option<Node>)],
        mut frames: Vec<Op>,
        ops: &mut Vec<u8>,
    ) -> Result<()> {
        // Lower each operation once so all bands reuse the same weight bank.
        let norm = self.selection.as_ref().map_or(self.end, |s| s.norm);
        frames.extend(c.lower(&scheduled[self.projection].0, None)?);
        frames.extend(c.lower(&scheduled[norm].0, None)?);
        if let Some(s) = &self.selection {
            frames.extend(c.lower(&scheduled[s.score].0, None)?);
        }
        for start in (0..self.rows).step_by(self.band as usize) {
            let mut local = frames.clone();
            let [
                Op::Tensor(TensorOp::Broadcast {
                    left,
                    right: Operand::Constant(m),
                    dst: a,
                    shape,
                    ..
                }),
                Op::Conv {
                    src, dst: b, hwc, ..
                },
                Op::Transformer(TransformerOp::LayerNorm {
                    src: values, dst, ..
                }),
                tail @ ..,
            ] = local.as_mut_slice()
            else {
                bail!("expected a frame projection")
            };
            let count = self.band.min(self.rows - start);
            let offset = start * hwc[2];
            let bytes = count * hwc[2];
            *left = sub(*left, offset, bytes)?;
            *m = sub(*m, start, count)?;
            if let Some(s) = &self.selection {
                let [
                    Op::Conv {
                        src,
                        dst: logits,
                        hwc: input,
                        ..
                    },
                ] = tail
                else {
                    bail!("expected a proposal classifier")
                };
                *dst = sub(*dst, 0, bytes)?;
                *src = *dst;
                *logits = sub(*logits, start * s.classes, count * s.classes)?;
                input[1] = count;
            } else {
                *dst = sub(*dst, offset, bytes)?;
            }
            shape[3] = count;
            hwc[1] = count;
            for span in [a, src, b, values] {
                *span = sub(*span, 0, bytes)?;
            }
            for op in local {
                ops.extend(postcard::to_allocvec(&op)?);
            }
        }
        if let Some(s) = &self.selection {
            let ranks = c.lower(&scheduled[s.rank].0, None)?;
            let take = c.lower(&scheduled[self.end].0, None)?;
            selection::replay(ops, &mut frames[..3], &ranks, &take)?;
        }
        Ok(())
    }
}

/// Release the input as the projection takes ownership of its address.
/// Only the projection can read it at that step, with the whole input in
/// the first output row. No view may retain a pointer into the old rows.
pub(super) fn reuse_prefix(
    src: usize,
    dst: usize,
    at: usize,
    shape: &[usize],
    owners: &[usize],
    life: &[Lifetime],
) -> Option<Vec<Lifetime>> {
    let (_, dims) = shape.split_last()?;
    let rows = dims.iter().try_fold(1usize, |n, &dim| n.checked_mul(dim))?;
    let (input, output) = (life[src].len as usize, life[dst].len as usize);
    if src == 0
        || owners[src] != src
        || owners[dst] != dst
        || life[src].first.checked_add(1)? != at
        || life[src].last != at
        || life[dst].first != at
        || owners
            .iter()
            .enumerate()
            .any(|(i, &root)| i != src && root == src)
        || rows == 0
        || input == 0
        || !input.is_multiple_of(rows)
        || !output.is_multiple_of(rows)
        || input / rows > nomi::qgraph::MAX_PREFIX_BYTES
        || output <= input
        || output / rows < input
    {
        return None;
    }
    let mut recycled = life.to_vec();
    recycled[src].last = at - 1;
    Some(recycled)
}
